using System;
using System.Collections.Generic;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.SuperResolution;
using AiDotNet.Diffusion.Video;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// Issue #3098: each video model's default scheduler samples the noise process of its reference checkpoint
/// (<c>scheduler/scheduler_config.json</c> of the diffusers checkpoint, or the paper's training objective).
/// </summary>
public class VideoCheckpointNoiseProcessDefaultsTests
{
    public static IEnumerable<object[]> FlowModels() => new[]
    {
        new object[] { "HunyuanVideo", (Func<DiffusionModelBase<float>>)(() => new HunyuanVideoModel<float>()) },
        new object[] { "HunyuanVideo15", (Func<DiffusionModelBase<float>>)(() => new HunyuanVideo15Model<float>()) },
        new object[] { "SkyReelsV1", (Func<DiffusionModelBase<float>>)(() => new SkyReelsV1Model<float>()) },
        new object[] { "LTXVideo", (Func<DiffusionModelBase<float>>)(() => new LTXVideoModel<float>()) },
        new object[] { "Mochi1", (Func<DiffusionModelBase<float>>)(() => new Mochi1Model<float>()) },
        new object[] { "Mochi1Preview", (Func<DiffusionModelBase<float>>)(() => new Mochi1PreviewModel<float>()) },
        new object[] { "OpenSora", (Func<DiffusionModelBase<float>>)(() => new OpenSoraModel<float>()) },
        new object[] { "OpenSora13", (Func<DiffusionModelBase<float>>)(() => new OpenSora13Model<float>()) },
        new object[] { "OpenSora2", (Func<DiffusionModelBase<float>>)(() => new OpenSora2Model<float>()) },
        new object[] { "StepVideo", (Func<DiffusionModelBase<float>>)(() => new StepVideoModel<float>()) },
        new object[] { "PyramidFlow", (Func<DiffusionModelBase<float>>)(() => new PyramidFlowModel<float>()) },
        new object[] { "MAGI1", (Func<DiffusionModelBase<float>>)(() => new MAGI1Model<float>()) },
        new object[] { "MovieGen", (Func<DiffusionModelBase<float>>)(() => new MovieGenModel<float>()) },
    };

    [Theory]
    [MemberData(nameof(FlowModels))]
    public void FlowModels_PredictVelocityOnTheFlowPath(string name, Func<DiffusionModelBase<float>> create)
    {
        // Rectified-flow / flow-matching checkpoints predict the velocity, not the noise.
        using var model = create();
        Assert.True(model.Scheduler is FlowMatchingScheduler<float>, name);
        Assert.Equal(DiffusionPredictionType.VPrediction, model.Scheduler.Config.PredictionType);
    }

    [Fact]
    public void Wan_UsesUniPcOnTheShiftedFlowPath()
    {
        // Wan-AI/Wan2.1-T2V-1.3B / -14B and Wan2.2-T2V-A14B: UniPCMultistepScheduler, bh2, order 2, flow_prediction,
        // use_flow_sigmas, flow_shift 3.0.
        foreach (var create in new Func<DiffusionModelBase<float>>[]
            { () => new Wan21Model<float>(), () => new WanVideoModel<float>(), () => new Wan22Model<float>() })
        {
            using var model = create();
            var scheduler = Assert.IsType<UniPCMultistepScheduler<float>>(model.Scheduler);
            Assert.Equal(DiffusionPredictionType.VPrediction, scheduler.Config.PredictionType);
            var state = scheduler.GetState();
            Assert.Equal(true, state["use_flow_sigmas"]);
            Assert.Equal(3.0, state["flow_shift"]);
            Assert.Equal(2, state["solver_order"]);
        }
    }

    [Fact]
    public void Wan_CustomizedOptionsKeepTheCheckpointSchedulerWithoutMutatingTheCaller()
    {
        // The documented facade example customizes unrelated options; PredictionType stays at its epsilon default,
        // which the flow-sigma UniPC scheduler rejects. The model resolves the checkpoint's v-prediction on a copy.
        foreach (var create in new Func<DiffusionModelOptions<float>, INoiseScheduler<float>?, DiffusionModelBase<float>>[]
        {
            (o, s) => new Wan21Model<float>(options: o, scheduler: s),
            (o, s) => new WanVideoModel<float>(options: o, scheduler: s),
            (o, s) => new Wan22Model<float>(options: o, scheduler: s),
        })
        {
            var options = new DiffusionModelOptions<float> { LatentChannels = 16, DefaultInferenceSteps = 50 };
            using (var model = create(options, null))
            {
                var scheduler = Assert.IsType<UniPCMultistepScheduler<float>>(model.Scheduler);
                Assert.Equal(DiffusionPredictionType.VPrediction, scheduler.Config.PredictionType);
                Assert.Equal(true, scheduler.GetState()["use_flow_sigmas"]);
            }
            Assert.Equal(DiffusionPredictionType.Epsilon, options.PredictionType);

            // An explicit scheduler is kept as given.
            var custom = new DDIMScheduler<float>(SchedulerConfig<float>.CreateDefault());
            using (var model = create(options, custom))
                Assert.Same(custom, model.Scheduler);
        }
    }

    private static void AssertVp(DiffusionModelBase<float> model, BetaSchedule schedule, double betaStart, double betaEnd,
        DiffusionPredictionType prediction)
    {
        var c = model.Scheduler.Config;
        Assert.Equal(1000, c.TrainTimesteps);
        Assert.Equal(schedule, c.BetaSchedule);
        Assert.Equal(betaStart, Convert.ToDouble(c.BetaStart), 6);
        Assert.Equal(betaEnd, Convert.ToDouble(c.BetaEnd), 6);
        Assert.Equal(prediction, c.PredictionType);
    }

    [Fact]
    public void UpscaleAVideo_IsTheReleasedDdimVPredictionSchedule()
    {
        // Upscale-A-Video release (pretrained_models/upscale_a_video/scheduler/scheduler_config.json): DDIMScheduler,
        // linear 0.0001-0.02, v_prediction, steps_offset 1, diffusers' default leading spacing.
        using var model = new UpscaleAVideoModel<float>();
        Assert.IsType<DDIMScheduler<float>>(model.Scheduler);
        AssertVp(model, BetaSchedule.Linear, 0.0001, 0.02, DiffusionPredictionType.VPrediction);
        Assert.Equal(TimestepSpacing.Leading, model.Scheduler.Config.TimestepSpacing);
        Assert.Equal(1, model.Scheduler.Config.StepsOffset);
        model.Scheduler.SetTimesteps(4);
        Assert.Equal(new[] { 751, 501, 251, 1 }, model.Scheduler.Timesteps);
    }

    [Fact]
    public void UpscaleAVideo_MaxNoiseLevelIsTheReleases200AndCustomizable()
    {
        // The release's model_index.json: max_noise_level 200.
        Assert.Equal(200, new UpscaleAVideoOptions<float>().MaxNoiseLevel);
        Assert.Throws<ArgumentOutOfRangeException>(() => new UpscaleAVideoOptions<float> { MaxNoiseLevel = -1 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new UpscaleAVideoOptions<float> { MaxNoiseLevel = 1000 });

        var input = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 3, 8, 8 });
        using var released = new UpscaleAVideoModel<float>(options: SmallUpscaleOptions(200));
        var rejected = Assert.Throws<ArgumentOutOfRangeException>(() => released.Upscale(input, numInferenceSteps: 1, noiseLevel: 201));
        Assert.Equal("noiseLevel", rejected.ParamName);

        // A raised bound accepts the level: validation passes and the call stops only at the missing text encoder.
        using var raised = new UpscaleAVideoModel<float>(options: SmallUpscaleOptions(350));
        Assert.Throws<InvalidOperationException>(() => raised.Upscale(input, numInferenceSteps: 1, noiseLevel: 300));
    }

    private static UpscaleAVideoOptions<float> SmallUpscaleOptions(int maxNoiseLevel) => new()
    {
        MaxNoiseLevel = maxNoiseLevel,
        NoisePredictor = new AiDotNet.Models.Options.DiffusionNoisePredictorOptions { BaseChannels = 32, NumResBlocks = 1, NumHeads = 2 },
        Vae = new AiDotNet.Models.Options.DiffusionVaeOptions { BaseChannels = 32, NumResBlocksPerLevel = 1, NumTemporalLayers = 1 },
    };

    private sealed class UpscaleProbe : UpscaleAVideoModel<double>
    {
        public UpscaleProbe(INoiseScheduler<double> scheduler) : base(scheduler: scheduler) { }
        public double InferenceAlpha(int timestep) => InferenceAlphaCumulativeProduct(timestep);
    }

    [Fact]
    public void UpscaleAVideo_PropagationUsesTheSchedulersInterpolatedSigma()
    {
        // Euler linspace over three steps samples at the fractional timestep 499.5, stored as 500; its sigma is the
        // interpolation of the training sigmas at 499 and 500, not the table value at 500.
        var config = new SchedulerConfig<double>(1000, 0.0001, 0.02, BetaSchedule.Linear)
        {
            TimestepSpacing = TimestepSpacing.Linspace
        };
        using var model = new UpscaleProbe(new EulerDiscreteScheduler<double>(config));
        model.Scheduler.SetTimesteps(3);
        int timestep = model.Scheduler.Timesteps[1];
        Assert.Equal(500, timestep);

        double Sigma(int t)
        {
            double a = model.Scheduler.GetAlphaCumulativeProduct(t);
            return Math.Sqrt((1.0 - a) / a);
        }
        double sigma = 0.5 * (Sigma(499) + Sigma(500));
        double expected = 1.0 / (1.0 + (sigma * sigma));
        double actual = model.InferenceAlpha(timestep);
        Assert.Equal(expected, actual, 12);
        Assert.True(Math.Abs(actual - model.Scheduler.GetAlphaCumulativeProduct(timestep)) > 1e-6);

        // A variance-preserving scheduler samples at the integer table value.
        using var ddim = new UpscaleProbe(new DDIMScheduler<double>(config));
        ddim.Scheduler.SetTimesteps(3);
        int ddimStep = ddim.Scheduler.Timesteps[1];
        Assert.Equal(ddim.Scheduler.GetAlphaCumulativeProduct(ddimStep), ddim.InferenceAlpha(ddimStep));
    }

    [Fact]
    public void CogVideoX_IsVpScaledLinearWithVPrediction()
    {
        // THUDM/CogVideoX-5b: CogVideoXDDIMScheduler, scaled_linear 0.00085 to 0.012, v_prediction.
        using var model = new CogVideoModel<float>();
        Assert.IsType<DDIMScheduler<float>>(model.Scheduler);
        AssertVp(model, BetaSchedule.ScaledLinear, 0.00085, 0.012, DiffusionPredictionType.VPrediction);
        Assert.True(model.Scheduler.Config.RescaleBetasZeroSnr);
        Assert.Equal(TimestepSpacing.Trailing, model.Scheduler.Config.TimestepSpacing);
        Assert.Equal(1.0, model.Scheduler.Config.SnrShiftScale);
        using var twoB = new CogVideoModel<float>(variant: "2B");
        Assert.Equal(3.0, twoB.Scheduler.Config.SnrShiftScale);
    }

    [Fact]
    public void CogVideoX15_IsVpScaledLinearWithVPrediction()
    {
        // THUDM/CogVideoX1.5-5B: CogVideoXDDIMScheduler, scaled_linear 0.00085 to 0.012, v_prediction (not a flow).
        using var model = new CogVideoX15Model<float>();
        Assert.IsType<DDIMScheduler<float>>(model.Scheduler);
        AssertVp(model, BetaSchedule.ScaledLinear, 0.00085, 0.012, DiffusionPredictionType.VPrediction);
        Assert.True(model.Scheduler.Config.RescaleBetasZeroSnr);
        Assert.Equal(TimestepSpacing.Trailing, model.Scheduler.Config.TimestepSpacing);
    }

    [Fact]
    public void Allegro_IsEulerAncestralLinearEpsilon()
    {
        // rhymes-ai/Allegro: EulerAncestralDiscreteScheduler, linear 0.0001 to 0.02, epsilon (not a flow).
        using var model = new AllegroModel<float>();
        Assert.IsType<EulerAncestralDiscreteScheduler<float>>(model.Scheduler);
        AssertVp(model, BetaSchedule.Linear, 0.0001, 0.02, DiffusionPredictionType.Epsilon);
        Assert.Equal(TimestepSpacing.Linspace, model.Scheduler.Config.TimestepSpacing);
    }

    [Fact]
    public void Latte_IsDdimLinearEpsilon()
    {
        // maxin-cn/Latte-1: DDIMScheduler, linear 0.0001 to 0.02, epsilon.
        using var model = new LatteModel<float>();
        Assert.IsType<DDIMScheduler<float>>(model.Scheduler);
        AssertVp(model, BetaSchedule.Linear, 0.0001, 0.02, DiffusionPredictionType.Epsilon);
        Assert.Equal(TimestepSpacing.Leading, model.Scheduler.Config.TimestepSpacing);
    }
}
