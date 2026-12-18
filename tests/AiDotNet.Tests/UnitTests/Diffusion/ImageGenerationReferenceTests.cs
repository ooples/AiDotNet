using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Diffusion.Attention;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// Regression tests for the image-generation correctness bugs of #2983, checked against diffusers 0.43 / torch 2.15
/// (float64) where a reference exists and against the serialization / batch contracts otherwise.
/// </summary>
public class ImageGenerationReferenceTests
{
    private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;

    private static Tensor<double> Ramp(int[] shape, Func<int, double> value)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<double>(shape, new Vector<double>(Enumerable.Range(0, count).Select(value).ToArray()));
    }

    private static void Fill(Tensor<double> tensor, Func<int, double> value)
    {
        var span = tensor.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = value(i);
        tensor.IncrementVersion();
    }

    private static Tensor<double> Field(object owner, string name)
        => Assert.IsType<Tensor<double>>(owner.GetType().GetField(name, Private)?.GetValue(owner));

    // Bug 1. diffusers Transformer2DModel (the Stable Diffusion U-Net attention block) with copied weights:
    //   torch.set_default_dtype(torch.float64); C, Cc, H = 16, 6, 2
    //   m = Transformer2DModel(num_attention_heads=2, attention_head_dim=8, in_channels=16, cross_attention_dim=6,
    //       norm_num_groups=16, use_linear_projection=True, num_layers=1)   # GEGLU feed-forward, LayerNorm eps 1e-5
    //   tensor number k (in diffusers parameter order: norm, proj_in, norm1, attn1 q/k/v/out(+bias), norm2, attn2,
    //   norm3, ff.net.0.proj, ff.net.2, proj_out; weight then bias) holds 0.2 sin(0.13 j + 0.7 k), plus 1 for norm
    //   weights; linear weights are filled in AiDotNet's [in, out] layout, so torch weight = that.T
    //   x = [sin(0.7j + 0.3)] as [1, 16, 2, 2]; ctx = [cos(0.45j)] as [1, 3, 6]
    //   m(x, encoder_hidden_states=ctx).sample.flatten()
    private static readonly double[] TransformerBlockReference =
    {
        0.148916744344087, 0.620037028490448, 0.744326539830093, 0.462401426226774,
        -0.0954276813354247, -0.824153522320779, -1.21747160924938, -1.09135272104269,
        -0.49897770811705, 0.111966803277615, 0.621941211698819, 0.790132402246043,
        0.551886719076559, -0.158710000937921, -0.838263838075626, -1.1681276757994,
        -0.970641501344274, -0.522529035724269, 0.133181363281164, 0.68716385039758,
        0.909082257279624, 0.507946517138638, -0.164150847495261, -0.792008491322986,
        -1.04294398440599, -0.985182889610284, -0.489510972197225, 0.21010655497197,
        0.828569503158964, 0.892277664930964, 0.517957235480024, -0.119118195177999,
        -0.669573090094083, -1.05064655638862, -0.948591247401277, -0.412099636626269,
        0.361225462203307, 0.841123650836694, 0.921977024454509, 0.565157317507685,
        -0.00275487164877371, -0.668831170133617, -1.01618319624401, -0.881944764939791,
        -0.267434144356101, 0.399150831284342, 0.88971495013513, 0.973150521212,
        0.674042881567804, 0.0112177534965968, -0.637831302692777, -0.968116371808921,
        -0.759539756669059, -0.212656605481966, 0.460318642444269, 0.942727494420087,
        1.07228518177624, 0.706720468221547, 0.0414347932740116, -0.610700540359047,
        -0.879626456646303, -0.697708369845836, -0.148953261008678, 0.508652981748385,
    };

    [Fact]
    public void Transformer_attention_block_matches_diffusers_transformer_2d_model()
    {
        var layer = new DiffusionCrossAttention<double>(queryDim: 16, contextDim: 6, numHeads: 2, spatialSize: 2,
            transformerBlock: true);
        var x = Ramp(new[] { 1, 16, 2, 2 }, j => Math.Sin(0.7 * j + 0.3));
        var context = Ramp(new[] { 1, 3, 6 }, j => Math.Cos(0.45 * j));
        _ = layer.ForwardWithContext(x, context); // materializes the lazy projections

        int k = 0;
        void Next(Tensor<double> tensor, double offset = 0)
        {
            int index = k++;
            Fill(tensor, j => offset + 0.2 * Math.Sin(0.13 * j + 0.7 * index));
        }
        object Part(string name) => Assert.IsAssignableFrom<object>(
            typeof(DiffusionCrossAttention<double>).GetField(name, Private)?.GetValue(layer));
        void Norm(string name) { var n = Part(name); Next(Field(n, "_gamma"), 1); Next(Field(n, "_beta")); }
        void Linear(string name) { var d = Part(name); Next(Field(d, "_weights")); Next(Field(d, "_biases")); }
        void Attention(string name)
        {
            var a = Part(name);
            Next(Field(a, "_queryWeights")); Next(Field(a, "_keyWeights")); Next(Field(a, "_valueWeights"));
            Next(Field(a, "_outputWeights")); Next(Field(a, "_outputBias"));
        }
        Norm("_groupNorm"); Linear("_projIn"); Norm("_norm1"); Attention("_selfAttention"); Norm("_norm2");
        Attention("_crossAttention"); Norm("_norm3"); Linear("_feedForwardIn"); Linear("_feedForwardOut");
        Linear("_projOut");
        Assert.Equal(26, k);

        var actual = layer.ForwardWithContext(x, context).ToArray();

        Assert.Equal(TransformerBlockReference.Length, actual.Length);
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(TransformerBlockReference[i], actual[i], 1e-10);
    }

    [Fact]
    public void Conditioned_unet_prediction_depends_on_the_noisy_latent()
    {
        // With one context token the softmax is 1 everywhere; without the residual every position became the same
        // vector and the conditioned prediction ignored the latent (max |eps(xa) - eps(xb)| was exactly 0).
        var unet = new UNetNoisePredictor<double>(inputChannels: 4, outputChannels: 4, baseChannels: 32,
            channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 1, 2 }, contextDim: 8,
            seed: 1, numHeads: 2, inputHeight: 8);
        var xa = Ramp(new[] { 1, 4, 8, 8 }, j => Math.Sin(0.31 * j));
        var xb = Ramp(new[] { 1, 4, 8, 8 }, j => Math.Cos(0.17 * j + 1.0));
        var oneToken = Ramp(new[] { 1, 1, 8 }, j => 0.5 - 0.1 * j);

        // The output convolution starts at zero (LDM's zero_module), so an untrained predictor returns zeros for every
        // latent. Give every weight a non-zero value first (one forward materializes the lazy layers), so the
        // comparison sees what the network computes from the latent.
        _ = unet.PredictNoise(xa, 500, oneToken);
        var weights = unet.GetParameters();
        unet.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(Enumerable.Range(0, weights.Length)
            .Select(i => 0.05 * Math.Sin(0.37 * i + 0.1)).ToArray()));

        var ea = unet.PredictNoise(xa, 500, oneToken).ToArray();
        var eb = unet.PredictNoise(xb, 500, oneToken).ToArray();

        Assert.True(ea.Zip(eb, (a, b) => Math.Abs(a - b)).Max() > 1e-6);
    }

    [Fact]
    public void Standard_vae_rejects_latents_of_another_width_and_keeps_its_parameter_count()
    {
        var vae = new StandardVAE<double>(inputChannels: 3, latentChannels: 4, baseChannels: 16,
            channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42);
        _ = vae.Decode(new Tensor<double>(new[] { 1, 4, 4, 4 }));
        long count = vae.ParameterCount;

        Assert.Throws<ArgumentException>(() => vae.Decode(new Tensor<double>(new[] { 1, 6, 4, 4 })));
        Assert.Equal(count, vae.ParameterCount);
    }

    // A 64x64 image: Stage C on the ceil(64 / 42.67) = 2x2 grid, Stage B on the 64 / 2 = 32x32 grid of the 2x VAE.
    private static StableCascadeModel<float> SmallCascade(IConditioningModule<float>? conditioner = null) =>
        new StableCascadeModel<float>(
            priorUnet: new UNetNoisePredictor<float>(inputChannels: 24, outputChannels: 24, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 1280,
                seed: 42, numHeads: 2, inputHeight: 2),
            decoderUnet: new UNetNoisePredictor<float>(inputChannels: 28, outputChannels: 4, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 2 }, contextDim: 1280,
                seed: 42, numHeads: 2, inputHeight: 32),
            vae: new StandardVAE<float>(inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, latentScaleFactor: 0.3611, seed: 42),
            conditioner: conditioner,
            seed: 42);

    [Fact]
    public void Stable_cascade_generates_through_stage_b_and_still_round_trips()
    {
        var model = SmallCascade();
        var image = model.Generate(new[] { 1, 3, 64, 64 }, 2, 7);
        Assert.Equal(new[] { 1, 3, 64, 64 }, image.Shape.ToArray());
        Assert.All(image.ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        Assert.Equal(image.ToArray(), model.Generate(new[] { 1, 3, 64, 64 }, 2, 7).ToArray());

        var restored = SmallCascade();
        restored.Deserialize(model.Serialize());
        Assert.Equal(model.GetParameters().ToArray(), restored.GetParameters().ToArray());
    }

    // Stable Cascade's image size is the one asked for: Stage C runs on the ceil(size / 42.67) grid and Stage B on
    // size / (VAE downsample factor), so a 24x24 Stage C latent with the 8x VAE decodes to 1024x1024, not 192x192.
    [Fact]
    public void Stable_cascade_generates_the_requested_image_size()
    {
        var model = SmallCascade(new FixedTextConditioner(1280));
        var image = model.GenerateFromText("a castle", width: 64, height: 64, numInferenceSteps: 2, guidanceScale: 1.0,
            seed: 7);
        Assert.Equal(new[] { 1, 3, 64, 64 }, image.Shape.ToArray());
        Assert.All(image.ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));

        // Without a requested size, a Stage C grid stands for grid * 42.67 pixels: 2 * 42.67 = 85 -> 84 (a multiple
        // of the 2x VAE), so the Stage B grid is 42x42 rather than the Stage C grid's 2x2.
        var prior = new Tensor<float>(Enumerable.Range(0, 24 * 2 * 2).Select(i => (i % 7 - 3) * 0.1f).ToArray(),
            new[] { 1, 24, 2, 2 });
        Assert.Equal(new[] { 1, 3, 84, 84 }, model.DecodeFromLatent(prior).Shape.ToArray());
    }

    // torch 2.15 (F:/refvenv), script stage_b_ref.py in the review scratchpad (b3ga-doc/stage_b_ref.py):
    //   x = torch.tensor([0.5, -1.25, 2.0, 0.75, -0.3, 1.1, 0.0, -2.2], dtype=torch.float32).reshape(1, 2, 2, 2)
    //   torch.nn.functional.interpolate(x, size=(5, 3), mode='bilinear', align_corners=True).flatten()
    // the resize the official Stable Cascade Stage B (Stability-AI/StableCascade modules/stage_b.py) applies to the
    // Stage C latent before its effnet mapper.
    private static readonly float[] StageBConditioningReference =
    {
        0.5f, -0.375f, -1.25f, 0.875f, 0.0625f, -0.75f, 1.25f, 0.5f, -0.25f, 1.625f, 0.9375f, 0.25f, 2.0f, 1.375f,
        0.75f, -0.3f, 0.4f, 1.1f, -0.225f, 0.025f, 0.275f, -0.15f, -0.35f, -0.55f, -0.075f, -0.725f, -1.3750001f,
        0.0f, -1.1f, -2.2f,
    };

    [Fact]
    public void Stable_cascade_stage_b_conditioning_matches_torch_bilinear_align_corners()
    {
        var model = SmallCascade();
        var prior = new Tensor<float>(new[] { 0.5f, -1.25f, 2.0f, 0.75f, -0.3f, 1.1f, 0.0f, -2.2f }, new[] { 1, 2, 2, 2 });

        var resized = model.StageBConditioning(prior, 5, 3);

        Assert.Equal(new[] { 1, 2, 5, 3 }, resized.Shape.ToArray());
        var actual = resized.ToArray();
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(StageBConditioningReference[i], actual[i], 5);
    }

    private sealed class FixedTextConditioner : IConditioningModule<float>
    {
        public FixedTextConditioner(int dimension) => EmbeddingDimension = dimension;

        public int EmbeddingDimension { get; }
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 1;

        public Tensor<float> Encode(Tensor<float> input) => EncodeText(input);

        public Tensor<float> EncodeText(Tensor<float> tokenIds, Tensor<float>? attentionMask = null)
            => Filled(tokenIds.Shape[0], 0.01f, new[] { tokenIds.Shape[0], 1, EmbeddingDimension });

        public Tensor<float> GetPooledEmbedding(Tensor<float> sequenceEmbeddings)
            => Filled(sequenceEmbeddings.Shape[0], 0.02f, new[] { sequenceEmbeddings.Shape[0], EmbeddingDimension });

        public Tensor<float> GetUnconditionalEmbedding(int batchSize)
            => Filled(batchSize, -0.01f, new[] { batchSize, 1, EmbeddingDimension });

        public Tensor<float> Tokenize(string text) => new(new float[1], new[] { 1, 1 });

        public Tensor<float> TokenizeBatch(string[] texts) => new(new float[texts.Length], new[] { texts.Length, 1 });

        private Tensor<float> Filled(int batch, float step, int[] shape)
        {
            var data = new float[batch * EmbeddingDimension];
            for (int i = 0; i < data.Length; i++) data[i] = (i % 97 + 1) * step;
            return new Tensor<float>(data, shape);
        }
    }

    [Fact]
    public void Consistency_model_round_trips_through_serialize()
    {
        static ConsistencyModel<float> Small() => new ConsistencyModel<float>(
            noisePredictor: new UNetNoisePredictor<float>(inputChannels: 4, outputChannels: 4, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 768,
                numHeads: 4, inputHeight: 8, seed: 42),
            vae: new StandardVAE<float>(inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
            seed: 42);
        var model = Small();
        var expected = model.Generate(new[] { 1, 4, 8, 8 }, 2, 3).ToArray();

        var restored = Small();
        restored.Deserialize(model.Serialize());

        Assert.Equal(model.GetParameters().ToArray(), restored.GetParameters().ToArray());
        Assert.Equal(expected, restored.Generate(new[] { 1, 4, 8, 8 }, 2, 3).ToArray());
    }

    // Bug 4. diffusers FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0) on the same base grid:
    //   ks = [round(999 - i * 999 / 4) for i in range(4)]  # 999, 749, 500, 250
    //   sch.set_timesteps(sigmas=[k / 999 for k in ks])   # shifted: 1.0, 0.89988, 0.75038, 0.50033, then 0
    //   x = [1.3, -0.7, 0.2, 2.1]; for t in sch.timesteps: x = sch.step(0.3 * x + 0.1, t, x).prev_sample
    // diffusers holds sigmas in float32 (0.856277763948927, -0.600388879385849, 0.0551111321582955, 1.43894436274174);
    // the values below are the same Euler steps with the shifted sigmas kept in float64.
    private static readonly double[] ShiftedEulerReference =
        { 0.856277824391415, -0.600388899353175, 0.0551111263318905, 1.43894451388925 };

    [Fact]
    public void Flow_matching_shift_matches_diffusers_flow_match_euler()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(), shift: 3.0);
        scheduler.SetTimesteps(4);
        Assert.Equal(new[] { 999, 899, 750, 500 }, scheduler.Timesteps);

        var sample = new Vector<double>(new[] { 1.3, -0.7, 0.2, 2.1 });
        foreach (int t in scheduler.Timesteps)
        {
            var velocity = new Vector<double>(sample.ToArray().Select(v => 0.3 * v + 0.1).ToArray());
            sample = scheduler.Step(velocity, t, sample, 0.0);
        }

        var actual = sample.ToArray();
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(ShiftedEulerReference[i], actual[i], 1e-12);
    }

    // Bug 4, FLUX's resolution-dependent shift. diffusers FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True,
    // base_shift=0.5, max_shift=1.15, base_image_seq_len=256, max_image_seq_len=4096) on the same base grid:
    //   mu = calculate_shift(1024, 256, 4096, 0.5, 1.15)   # 0.63; 1024 tokens = a 64x64 latent in 2x2 patches
    //   sch.set_timesteps(sigmas=[k / 999 for k in (999, 749, 500, 250)], mu=mu)  # 1.0, 0.84906, 0.65294, 0.38526, 0
    //   x = [1.3, -0.7, 0.2, 2.1]; for t in sch.timesteps: x = sch.step(0.3 * x + 0.1, t, x).prev_sample
    // diffusers' float32 sigmas give 0.860432161780603, -0.601321529344637, 0.0564676902032325, 1.44513377369193; the
    // values below keep time_shift(mu, 1, t) in float64.
    private static readonly double[] DynamicShiftEulerReference =
        { 0.860432254234885, -0.601321526460892, 0.0564676748522073, 1.4451337665132 };

    [Fact]
    public void Flow_matching_dynamic_shift_matches_diffusers_for_the_sample_token_count()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(),
            useDynamicShifting: true, baseShift: 0.5, maxShift: 1.15, baseImageSequenceLength: 256,
            maxImageSequenceLength: 4096);
        Assert.Throws<InvalidOperationException>(() => scheduler.SetTimesteps(4));

        var aware = typeof(FlowMatchingScheduler<double>).GetInterfaces().Single(i => i.Name == "IImageSequenceLengthAware");
        aware.GetMethod("SetImageSequenceLength")?.Invoke(scheduler, new object[] { 1024 });
        scheduler.SetTimesteps(4);
        Assert.Equal(new[] { 999, 848, 652, 385 }, scheduler.Timesteps);

        var sample = new Vector<double>(new[] { 1.3, -0.7, 0.2, 2.1 });
        foreach (int t in scheduler.Timesteps)
        {
            var velocity = new Vector<double>(sample.ToArray().Select(v => 0.3 * v + 0.1).ToArray());
            sample = scheduler.Step(velocity, t, sample, 0.0);
        }

        var actual = sample.ToArray();
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(DynamicShiftEulerReference[i], actual[i], 1e-12);
    }

    [Fact]
    public void Flux_sets_the_shift_from_the_latent_it_generates()
    {
        // A 64x64 FLUX.1 latent is 32x32 = 1024 packed tokens, so its schedule is the one above; 128x128 (4096 tokens,
        // diffusers mu = 1.15) shifts further.
        var model = new Flux1Model<float>();
        var setTimesteps = typeof(AiDotNet.Diffusion.DiffusionModelBase<float>).GetMethod("SetSchedulerTimesteps", Private);
        Assert.NotNull(setTimesteps);
        setTimesteps?.Invoke(model, new object[] { 4, new[] { 1, 16, 64, 64 } });
        Assert.Equal(new[] { 999, 848, 652, 385 }, model.Scheduler.Timesteps);
        setTimesteps?.Invoke(model, new object[] { 4, new[] { 1, 16, 128, 128 } });
        Assert.Equal(new[] { 999, 904, 759, 513 }, model.Scheduler.Timesteps);
    }

    // FLUX.2's shift. diffusers Flux2Pipeline: mu = compute_empirical_mu(image_seq_len, num_inference_steps), passed to
    // FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True).set_timesteps(..., mu=mu). With 4 steps on the base grid
    // (sigmas = [k / 999 for k in (999, 749, 500, 250)]):
    //   1024 tokens: mu = 2.0306897079499455, sigmas 1.0, 0.95803, 0.88419, 0.71777 -> timesteps 999, 957, 883, 717
    //   6400 tokens (> 4300, the linear branch): mu = 1.53999466 -> timesteps 999, 932, 823, 608
    //   Euler x = [1.3, -0.7, 0.2, 2.1], v = 0.3 x + 0.1 at 1024 tokens, sigmas in float64 (diffusers' float32 sigmas:
    //   0.842341659357208, -0.597260385506661, 0.0505605500842364, 1.41818242449085)
    private static readonly double[] Flux2EulerReference =
        { 0.842341672458781, -0.59726037544993, 0.0505605461089896, 1.41818249162227 };

    [Fact]
    public void Flux2_empirical_mu_matches_diffusers_flux2_pipeline()
    {
        var scheduler = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(),
            useDynamicShifting: true, dynamicShiftRule: AiDotNet.Enums.FlowMatchingDynamicShiftRule.Flux2Empirical);
        var aware = typeof(FlowMatchingScheduler<double>).GetInterfaces().Single(i => i.Name == "IImageSequenceLengthAware");
        var setLength = aware.GetMethod("SetImageSequenceLength");

        setLength?.Invoke(scheduler, new object[] { 6400 });
        scheduler.SetTimesteps(4);
        Assert.Equal(new[] { 999, 932, 823, 608 }, scheduler.Timesteps);

        setLength?.Invoke(scheduler, new object[] { 1024 });
        scheduler.SetTimesteps(4);
        Assert.Equal(new[] { 999, 957, 883, 717 }, scheduler.Timesteps);
        var sample = new Vector<double>(new[] { 1.3, -0.7, 0.2, 2.1 });
        foreach (int t in scheduler.Timesteps)
        {
            var velocity = new Vector<double>(sample.ToArray().Select(v => 0.3 * v + 0.1).ToArray());
            sample = scheduler.Step(velocity, t, sample, 0.0);
        }
        var actual = sample.ToArray();
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(Flux2EulerReference[i], actual[i], 1e-12);

        // The model's default scheduler uses the rule, with the token count of the latent it generates.
        var model = new Flux2Model<float>();
        var setTimesteps = typeof(AiDotNet.Diffusion.DiffusionModelBase<float>).GetMethod("SetSchedulerTimesteps", Private);
        setTimesteps?.Invoke(model, new object[] { 4, new[] { 1, 32, 64, 64 } });
        Assert.Equal(new[] { 999, 957, 883, 717 }, model.Scheduler.Timesteps);
    }

    [Fact]
    public void Rectified_flow_models_default_to_the_flow_matching_scheduler()
    {
        Assert.IsType<FlowMatchingScheduler<float>>(new Flux1Model<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new StableDiffusion3Model<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new StableDiffusion35Model<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new Flux2Model<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new HiDreamModel<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new LuminaImage2Model<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new LuminaT2XModel<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new PlaygroundV3Model<float>().Scheduler);
        Assert.IsType<FlowMatchingScheduler<float>>(new SANAModel<float>().Scheduler);
    }

    [Fact]
    public void Video_unet_broadcasts_one_timestep_over_the_batch()
    {
        var predictor = new VideoUNetPredictor<double>(baseChannels: 32, numResBlocks: 1, numHeads: 2,
            numTemporalLayers: 1, contextDim: 32, inputHeight: 8, inputWidth: 8, seed: 42);
        var a = Ramp(new[] { 1, 4, 8, 8 }, j => Math.Sin(0.23 * j));
        var b = Ramp(new[] { 1, 4, 8, 8 }, j => Math.Cos(0.11 * j + 0.5));
        var batch = new Tensor<double>(new[] { 2, 4, 8, 8 },
            new Vector<double>(a.ToArray().Concat(b.ToArray()).ToArray()));

        var expectedA = predictor.PredictNoise(a, 500, null).ToArray();
        var expectedB = predictor.PredictNoise(b, 500, null).ToArray();
        var actual = predictor.PredictNoise(batch, 500, null).ToArray();

        var expected = expectedA.Concat(expectedB).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(expected[i], actual[i], 1e-9);
    }
}
