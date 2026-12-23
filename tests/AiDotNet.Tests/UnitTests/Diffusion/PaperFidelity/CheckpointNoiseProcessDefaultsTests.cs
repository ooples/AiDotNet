using System;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// Issue #3095: each model's default scheduler samples the noise process of its reference diffusers checkpoint
/// (<c>scheduler/scheduler_config.json</c>: scheduler family, beta schedule and range, training timesteps, prediction type).
/// </summary>
public class CheckpointNoiseProcessDefaultsTests
{
    private static void AssertVp(INoiseScheduler<float> scheduler, int trainTimesteps, BetaSchedule schedule,
        double betaStart, double betaEnd, DiffusionPredictionType prediction)
    {
        var c = scheduler.Config;
        Assert.Equal(trainTimesteps, c.TrainTimesteps);
        Assert.Equal(schedule, c.BetaSchedule);
        Assert.Equal(betaStart, c.BetaStart, 6);
        Assert.Equal(betaEnd, c.BetaEnd, 6);
        Assert.Equal(prediction, c.PredictionType);
    }

    [Fact]
    public void PixArtAlpha_UsesDpmSolverWithLinearBetas()
    {
        // PixArt-alpha/PixArt-XL-2-1024-MS: DPMSolverMultistepScheduler, linear 0.0001 to 0.02, epsilon.
        using var model = new PixArtModel<float>();
        Assert.IsType<DPMSolverMultistepScheduler<float>>(model.Scheduler);
        AssertVp(model.Scheduler, 1000, BetaSchedule.Linear, 0.0001, 0.02, DiffusionPredictionType.Epsilon);
        Assert.Equal(TimestepSpacing.Linspace, model.Scheduler.Config.TimestepSpacing);
    }

    [Fact]
    public void PixArtSigma_UsesLinearBetas()
    {
        // PixArt-alpha/PixArt-Sigma-XL-2-1024-MS: DPMSolverMultistepScheduler, linear 0.0001 to 0.02, epsilon.
        using var model = new PixArtSigmaModel<float>();
        Assert.IsType<DPMSolverMultistepScheduler<float>>(model.Scheduler);
        AssertVp(model.Scheduler, 1000, BetaSchedule.Linear, 0.0001, 0.02, DiffusionPredictionType.Epsilon);
    }

    [Fact]
    public void HunyuanDiT_UsesBetaEnd0018AndVPrediction()
    {
        // Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers: scaled_linear 0.00085 to 0.018, v_prediction.
        using var model = new HunyuanDiTModel<float>();
        AssertVp(model.Scheduler, 1000, BetaSchedule.ScaledLinear, 0.00085, 0.018, DiffusionPredictionType.VPrediction);
        Assert.Equal(TimestepSpacing.Leading, model.Scheduler.Config.TimestepSpacing);
        Assert.Equal(1, model.Scheduler.Config.StepsOffset);
    }

    [Fact]
    public void Kolors_UsesBetaEnd0014Over1100Steps()
    {
        // Kwai-Kolors/Kolors-diffusers: EulerDiscreteScheduler, scaled_linear 0.00085 to 0.014, 1100 timesteps, epsilon.
        using var model = new KolorsModel<float>();
        Assert.IsType<EulerDiscreteScheduler<float>>(model.Scheduler);
        AssertVp(model.Scheduler, 1100, BetaSchedule.ScaledLinear, 0.00085, 0.014, DiffusionPredictionType.Epsilon);
        Assert.Equal(TimestepSpacing.Leading, model.Scheduler.Config.TimestepSpacing);
        Assert.Equal(1, model.Scheduler.Config.StepsOffset);
    }

    [Fact]
    public void Kandinsky3_UsesSquaredCosineBetas()
    {
        // kandinsky-community/kandinsky-3: squaredcos_cap_v2, epsilon, clip_sample.
        using var model = new KandinskyModel<float>();
        Assert.Equal(BetaSchedule.SquaredCosine, model.Scheduler.Config.BetaSchedule);
        Assert.Equal(DiffusionPredictionType.Epsilon, model.Scheduler.Config.PredictionType);
        Assert.True(model.Scheduler.Config.ClipSample);
    }

    [Fact]
    public void CogView4_SamplesARectifiedFlowWithVelocity()
    {
        // THUDM/CogView4-6B: FlowMatchEulerDiscreteScheduler.
        using var model = new CogView4Model<float>();
        Assert.IsType<FlowMatchingScheduler<float>>(model.Scheduler);
        Assert.Equal(DiffusionPredictionType.VPrediction, model.Scheduler.Config.PredictionType);
    }

    [Fact]
    public void OmniGen_SamplesARectifiedFlowWithVelocity()
    {
        // Shitao/OmniGen-v1-diffusers: FlowMatchEulerDiscreteScheduler, shift 1.0.
        using var model = new OmniGenModel<float>();
        Assert.IsType<FlowMatchingScheduler<float>>(model.Scheduler);
        Assert.Equal(DiffusionPredictionType.VPrediction, model.Scheduler.Config.PredictionType);
    }

    [Fact]
    public void PixArtDeltaLcm_UsesPixArtsLinearBetas()
    {
        // PixArt-alpha/PixArt-LCM-XL-2-1024-MS: LCMScheduler, linear 0.0001 to 0.02, epsilon, 1000 steps.
        using var model = new PixArtDeltaLCMModel<float>();
        Assert.IsType<LCMScheduler<float>>(model.Scheduler);
        AssertVp(model.Scheduler, 1000, BetaSchedule.Linear, 0.0001, 0.02, DiffusionPredictionType.Epsilon);
    }

    [Fact]
    public void AuraFlow_SamplesARectifiedFlowWithVelocity()
    {
        // fal/AuraFlow: FlowMatchEulerDiscreteScheduler.
        using var model = new AuraFlowModel<float>();
        Assert.IsType<FlowMatchingScheduler<float>>(model.Scheduler);
        Assert.Equal(DiffusionPredictionType.VPrediction, model.Scheduler.Config.PredictionType);
    }
}
