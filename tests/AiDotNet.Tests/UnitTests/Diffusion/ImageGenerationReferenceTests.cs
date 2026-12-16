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

    // Bug 1. diffusers' BasicTransformerBlock cross-attention sub-block, x + attn2(norm2(x), context):
    //   torch.set_default_dtype(torch.float64); C, Cc = 8, 6
    //   x = [sin(0.7j + 0.3)] as [1, 8, 2, 2]; ctx = [cos(0.45j)] as [1, 3, 6]
    //   fill(shape, c) = [0.3 sin(0.37j + c)] (AiDotNet [in, out] layout, so torch weight = fill(...).T)
    //   Wq, Wk, Wv, Wo = fill((8,8),.1), fill((6,8),.2), fill((6,8),.3), fill((8,8),.4); bo = [0.02j - 0.05]
    //   ln = nn.LayerNorm(8, eps=1e-5), weight [1 + 0.1 sin(j+1)], bias [0.05 cos(j+1)]
    //   attn = diffusers Attention(query_dim=8, cross_attention_dim=6, heads=2, dim_head=4, bias=False, out_bias=True)
    //   tok = x.permute(0,2,3,1).reshape(1,4,8); y = (attn(ln(tok), encoder_hidden_states=ctx) + tok)
    //   y.reshape(1,2,2,8).permute(0,3,1,2).flatten()
    private static readonly double[] CrossAttentionBlockReference =
    {
        0.246035408422674, 0.793099708727423, 0.944640976949836, 0.628940272617696, 0.00867192073032663,
        -0.642531064101712, -1.00496098261529, -0.909220340191004, -0.389815665453527, 0.298657404104937,
        0.842251003854174, 0.983776690872339, 0.664803786411817, 0.0300710101721362, -0.614256585749398,
        -0.966931672798965, -0.854738906910914, -0.334117432851927, 0.357178002571524, 0.892210487102659,
        1.02762085914029, 0.694012887771331, 0.0565963688086999, -0.586426518609697, -0.921841923977645,
        -0.80301464827377, -0.274732819862769, 0.413399181770265, 0.952293937473383, 1.06934339981098,
        0.724589833234173, 0.0796256296305013,
    };

    [Fact]
    public void Residual_cross_attention_matches_diffusers_basic_transformer_block()
    {
        var layer = new DiffusionCrossAttention<double>(queryDim: 8, contextDim: 6, numHeads: 2, spatialSize: 2,
            residualLayerNorm: true);
        var x = Ramp(new[] { 1, 8, 2, 2 }, j => Math.Sin(0.7 * j + 0.3));
        var context = Ramp(new[] { 1, 3, 6 }, j => Math.Cos(0.45 * j));
        _ = layer.ForwardWithContext(x, context); // materializes the lazy projections

        var norm = Assert.IsType<LayerNormalizationLayer<double>>(
            typeof(DiffusionCrossAttention<double>).GetField("_norm", Private)?.GetValue(layer));
        Fill(Field(norm, "_gamma"), j => 1 + 0.1 * Math.Sin(j + 1));
        Fill(Field(norm, "_beta"), j => 0.05 * Math.Cos(j + 1));
        var attention = Assert.IsType<CrossAttentionLayer<double>>(
            typeof(DiffusionCrossAttention<double>).GetField("_crossAttention", Private)?.GetValue(layer));
        Fill(Field(attention, "_queryWeights"), j => 0.3 * Math.Sin(0.37 * j + 0.1));
        Fill(Field(attention, "_keyWeights"), j => 0.3 * Math.Sin(0.37 * j + 0.2));
        Fill(Field(attention, "_valueWeights"), j => 0.3 * Math.Sin(0.37 * j + 0.3));
        Fill(Field(attention, "_outputWeights"), j => 0.3 * Math.Sin(0.37 * j + 0.4));
        Fill(Field(attention, "_outputBias"), j => 0.02 * j - 0.05);

        var actual = layer.ForwardWithContext(x, context).ToArray();

        Assert.Equal(CrossAttentionBlockReference.Length, actual.Length);
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(CrossAttentionBlockReference[i], actual[i], 1e-10);
    }

    [Fact]
    public void Conditioned_unet_prediction_depends_on_the_noisy_latent()
    {
        // With one context token the softmax is 1 everywhere; without the residual every position became the same
        // vector and the conditioned prediction ignored the latent (max |eps(xa) - eps(xb)| was exactly 0).
        var unet = new UNetNoisePredictor<double>(inputChannels: 4, outputChannels: 4, baseChannels: 32,
            channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 0, 1 }, contextDim: 8,
            seed: 1, numHeads: 2, inputHeight: 8);
        var xa = Ramp(new[] { 1, 4, 8, 8 }, j => Math.Sin(0.31 * j));
        var xb = Ramp(new[] { 1, 4, 8, 8 }, j => Math.Cos(0.17 * j + 1.0));
        var oneToken = Ramp(new[] { 1, 1, 8 }, j => 0.5 - 0.1 * j);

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

    private static StableCascadeModel<float> SmallCascade() => new StableCascadeModel<float>(
        priorUnet: new UNetNoisePredictor<float>(inputChannels: 24, outputChannels: 24, baseChannels: 32,
            channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 1280,
            seed: 42, numHeads: 2, inputHeight: 4),
        decoderUnet: new UNetNoisePredictor<float>(inputChannels: 28, outputChannels: 4, baseChannels: 32,
            channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 1280,
            seed: 42, numHeads: 2, inputHeight: 4),
        vae: new StandardVAE<float>(inputChannels: 3, latentChannels: 4, baseChannels: 16,
            channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, latentScaleFactor: 0.3611, seed: 42),
        seed: 42);

    [Fact]
    public void Stable_cascade_generates_through_stage_b_and_still_round_trips()
    {
        var model = SmallCascade();
        var image = model.Generate(new[] { 1, 3, 8, 8 }, 2, 7);
        Assert.Equal(new[] { 1, 3, 8, 8 }, image.Shape.ToArray());
        Assert.All(image.ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        Assert.Equal(image.ToArray(), model.Generate(new[] { 1, 3, 8, 8 }, 2, 7).ToArray());

        var restored = SmallCascade();
        restored.Deserialize(model.Serialize());
        Assert.Equal(model.GetParameters().ToArray(), restored.GetParameters().ToArray());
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
