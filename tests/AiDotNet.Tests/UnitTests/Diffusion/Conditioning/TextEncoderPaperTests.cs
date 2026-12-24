using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Conditioning;

/// <summary>Stable Diffusion 3's combined text conditioning against diffusers' StableDiffusion3Pipeline.encode_prompt.</summary>
public class TripleTextConditionerPaperTests
{
    private const int ClipLength = 9, T5Length = 10, Width = 28;

    // The fixtures' widths, for encoders that are left out: a missing encoder has none of its own.
    private static TripleTextConditioner<double>.Widths FixtureWidths(TextEncoderReference clipL, TextEncoderReference clipG)
    {
        var l = Clip(clipL);
        var g = Clip(clipG);
        return new(l.EmbeddingDimension, l.PooledEmbeddingDimension, g.EmbeddingDimension, g.PooledEmbeddingDimension, Width);
    }

    private static CLIPTextConditioner<double> Clip(TextEncoderReference reference) =>
        new(TextEncoderReference.Tokenizer(), options: new CLIPTextConditionerOptions { Pretrained = reference.Checkpoint() });

    [Theory(Timeout = 300000)]
    [InlineData(true, true, true)]
    [InlineData(true, true, false)]
    [InlineData(false, true, true)]
    [InlineData(true, false, true)]
    [InlineData(false, false, true)]
    [InlineData(true, false, false)]
    public async Task JointSequenceAndPooledText_MatchTheReference(bool useClipL, bool useClipG, bool useT5)
    {
        await Task.Yield();
        using var clipL = new TextEncoderReference("clip_quick");
        using var clipG = new TextEncoderReference("clip_gelu");
        using var t5 = new TextEncoderReference("t5_wide");
        var widths = FixtureWidths(clipL, clipG);
        var all = new TripleTextConditioner<double>(Clip(clipL), Clip(clipG), new T5TextConditioner<double>(
            TextEncoderReference.Tokenizer(), options: new T5TextConditionerOptions { Pretrained = t5.Checkpoint() }), widths, T5Length);
        // The options class switches encoders off this way; null encoders must give the same.
        var model = all.With(useClipL, useClipG, useT5, T5Length);

        var expected = TextEncoderReference.Combination("sd3");
        var ids = new[] { ("clip_l", ClipLength, useClipL), ("clip_g", ClipLength, useClipG), ("t5", T5Length, useT5) }
            .Where(part => part.Item3)
            .Select(part => (Values: TextEncoderReference.Values(expected, part.Item1), Length: part.Item2)).ToArray();
        var rows = Enumerable.Range(0, 2).SelectMany(b => ids.SelectMany(part => part.Values.Skip(b * part.Length).Take(part.Length))).ToArray();
        Assert.Equal(rows.Length / 2, model.MaxSequenceLength);
        Assert.Equal(model.MaxSequenceLength, model.TokenizeBatch(new[] { "a cat", "the dog" }).Shape[1]);
        var sequence = model.EncodeText(new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(
            new[] { 2, rows.Length / 2 }, new AiDotNet.Tensors.LinearAlgebra.Vector<double>(rows)));

        // diffusers has no pipeline without a CLIP encoder: there the reference is its result with that encoder's columns zero.
        string suffix = useT5 ? string.Empty : "_without_t5";
        // CLIP's length is unknown without either encoder, and the published 77 takes its place.
        int clipLength = useClipL || useClipG ? ClipLength : 77;
        var states = TextEncoderReference.Values(expected, "sequence" + suffix);
        var pooled = TextEncoderReference.Values(expected, "pooled" + suffix);
        var wantedStates = new double[2 * (clipLength + T5Length) * Width];
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < ClipLength + T5Length; t++)
                for (int d = 0; d < Width; d++)
                {
                    bool kept = t >= ClipLength ? useT5 : d < widths.ClipL ? useClipL : useClipG;
                    int row = t >= ClipLength ? t - ClipLength + clipLength : t;
                    if (kept) wantedStates[(b * (clipLength + T5Length) + row) * Width + d] = states[(b * (ClipLength + T5Length) + t) * Width + d];
                }
        int pooledWidth = widths.ClipLPooled + widths.ClipGPooled;
        var wantedPooled = pooled.Select((value, i) => (i % pooledWidth < widths.ClipLPooled ? useClipL : useClipG) ? value : 0.0).ToArray();

        Assert.Equal(new[] { 2, clipLength + T5Length, Width }, sequence.Shape.ToArray());
        TextEncoderReference.Same(wantedStates, sequence, "sequence");
        TextEncoderReference.Same(wantedPooled, model.GetPooledEmbedding(sequence), "pooled");
        Assert.Throws<ArgumentException>(() => model.GetPooledEmbedding(sequence.Clone()));

        // The prompt route a diffusion model takes gives the same tensors as encoding with all encoders at once.
        var (prompt, promptPooled) = model.EncodeTriple("a cat");
        Assert.Equal(prompt.ToArray(), model.EncodeText(model.Tokenize("a cat")).ToArray());
        Assert.Equal(promptPooled.ToArray(), model.GetCombinedPooledEmbedding("a cat").ToArray());
        Assert.Equal(model.EncodeTriple(string.Empty).SequenceEmbeddings.ToArray(), model.GetUnconditionalEmbedding(1).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Encoders_AtLeastOne_AndT5ReadsThePublishedLength()
    {
        await Task.Yield();
        Assert.Throws<ArgumentException>(() => new TripleTextConditioner<double>(null, null, null));

        // Another text encoder in CLIP's place gives its states and pooled text; one without a pooled text is refused there.
        var own = new SigLIPTextConditioner<double>(TextEncoderReference.Tokenizer(), options: new SigLIPTextConditionerOptions
        {
            HiddenSize = 12, NumLayers = 1, NumHeads = 3, IntermediateSize = 16, MaxSequenceLength = 9,
        });
        var withOwn = new TripleTextConditioner<double>(own, null, null);
        var (states, pooledText) = withOwn.EncodeTriple("a cat");
        var ownStates = own.EncodeText(own.Tokenize("a cat"));
        Assert.Equal(new[] { 1, 9 + 256, 4096 }, states.Shape.ToArray());
        Assert.Equal(ownStates.ToArray().Take(12), states.ToArray().Take(12));
        Assert.Equal(own.GetPooledEmbedding(ownStates).ToArray(), pooledText.ToArray().Take(own.PooledEmbeddingDimension));

        using var t5 = new TextEncoderReference("t5_wide");
        var encoder = new T5TextConditioner<double>(TextEncoderReference.Tokenizer(), options: new T5TextConditionerOptions { Pretrained = t5.Checkpoint() });
        Assert.Throws<ArgumentException>(() => new TripleTextConditioner<double>(encoder, null, null));
        var triple = new TripleTextConditioner<double>(null, null, encoder);
        Assert.Equal(512, encoder.MaxSequenceLength);
        Assert.Equal(new[] { 1, 256 }, triple.Tokenize("a cat").Shape.ToArray());

        var options = new AiDotNet.Diffusion.TextToImage.StableDiffusion3Options<double> { T5SequenceLength = 40, UseClipL = false };
        var copy = new AiDotNet.Diffusion.TextToImage.StableDiffusion3Options<double>(options);
        Assert.False(copy.UseClipL);
        var applied = copy.Apply(triple);
        Assert.NotNull(applied);
        Assert.Equal(new[] { 1, 40 }, applied?.Tokenize("a cat").Shape.ToArray());
        options.UseT5 = false;
        Assert.Throws<ArgumentException>(() => options.Apply(triple));
        Assert.Throws<ArgumentOutOfRangeException>(() => options.T5SequenceLength = 0);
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
        var model = Create(reference.Checkpoint(rename: n => n == "text_projection.weight" ? null : n,
            config: c => c["architectures"] = new Newtonsoft.Json.Linq.JArray("CLIPTextModel")));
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

/// <summary>Dropout on the shared training path for the CLIP and T5 text stacks.</summary>
public class TextEncoderDropoutTests
{
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TrainingRedrawsSeededMasksAndPredictionRemainsDeterministic(bool t5)
    {
        await Task.Yield();
        var input = new Tensor<float>(Enumerable.Range(1, 8).Select(i => (float)i).ToArray(), new[] { 1, 8 });
        var target = new Tensor<float>(Enumerable.Range(0, 128).Select(i => (float)Math.Cos(i)).ToArray(), new[] { 1, 8, 16 });

        (float[] Prediction, float[] Parameters, float[] First, float[] Second) Run(double rate)
        {
            var architecture = new NeuralNetworkArchitecture<float>(InputType.TwoDimensional, NeuralNetworkTaskType.Custom,
                complexity: NetworkComplexity.Deep, inputSize: 1) { RandomSeed = 1337 };
            var tokenizer = AiDotNet.Tokenization.ClipTokenizerFactory.CreateShapeCompatibleForTesting(32);
            using TextConditioningBase<float> model = t5
                ? new T5TextConditioner<float>(tokenizer, architecture, new T5TextConditionerOptions
                {
                    HiddenSize = 16, NumLayers = 1, NumHeads = 2, VocabularySize = 32, FeedForwardSize = 64,
                    KeyValueSize = 8, DropoutRate = rate, Seed = 1337
                })
                : new SigLIP2TextConditioner<float>(tokenizer, architecture, new SigLIP2TextConditionerOptions
                {
                    HiddenSize = 16, NumLayers = 1, NumHeads = 2, VocabularySize = 32, IntermediateSize = 64,
                    AttentionDropout = rate, Seed = 1337
                });
            model.SetTrainingMode(false);
            var prediction = model.Predict(input).ToArray();
            Assert.Equal(prediction, model.Predict(input).ToArray());
            model.SetTrainingMode(true);

            float[] Step()
            {
                using var capture = CompiledStepRandom<float>.CaptureDraws();
                model.Train(input, target);
                // Replays overwrite their recorded masks in place. Snapshot this step's masks.
                return capture.Draws.Cast<Tensor<float>>().SelectMany(mask => mask.ToArray()).ToArray();
            }

            var first = Step();
            var second = Step();
            return (prediction, model.GetParameters().ToArray(), first, second);
        }

        var off = Run(0.0);
        var on = Run(0.1);
        var repeat = Run(0.1);
        Assert.Equal(off.Prediction, on.Prediction);
        Assert.Empty(off.First);
        Assert.Empty(off.Second);
        Assert.NotEmpty(on.First);
        Assert.NotEmpty(on.Second);
        Assert.NotEqual(on.First, on.Second);
        Assert.Equal(on.First, repeat.First);
        Assert.Equal(on.Second, repeat.Second);
        Assert.Equal(on.Parameters, repeat.Parameters);
        Assert.NotEqual(off.Parameters, on.Parameters);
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
    internal static void AssertTeacherLayerOption<T>(Type fixtureType)
    {
        // The generic fixture has no checkpoint. Use one student block and a two-block teacher,
        // so the default first block and the explicit second block are both valid choices.
        using var reference = new TextEncoderReference("t5_v11");
        var teacher = reference.Checkpoint();
        var ids = reference.Ids.Cast<T>();
        var probe = new OptionSensitivityProbe<DistilledT5TextConditioner<T>>(
            () => new DistilledT5TextConditioner<T>(TextEncoderReference.Tokenizer(), options: new DistilledT5TextConditionerOptions
            {
                Pretrained = teacher, NumLayers = 1,
            }),
            model => OptionSensitivityHarness.Fingerprint(model.EncodeText(ids).Cast<double>().ToArray()),
            train: null,
            // Configuration replay leaves weight restoration to the caller. Load the teacher
            // through each rebuilt student's own mapping before observing its encoded tokens.
            prepareModel: model =>
            {
                using var checkpoint = TextEncoderCheckpoint.OpenWeights((DistilledT5TextConditionerOptions)model.GetOptions(), _ => true)
                    ?? throw new InvalidOperationException("The teacher checkpoint was lost during student reconstruction.");
                model.LoadTorchWeights(checkpoint.Weights);
            },
            controlGroup: "t5-teacher");
        OptionSensitivityHarness.AssertChangesObservableBehaviour(fixtureType, nameof(DistilledT5TextConditionerOptions.TeacherLayers), probe);
    }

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
        var first = OnlyBlock(0);
        var second = OnlyBlock(1);
        Assert.NotEqual(first, second);
        Assert.Equal(first, Create(teacher, 1).EncodeText(reference.Ids).ToArray());
        Assert.Equal(second, Create(teacher, 1, new[] { 1 }).EncodeText(reference.Ids).ToArray());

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
