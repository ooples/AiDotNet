using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.Video;

/// <summary>
/// The Wan checkpoints' sampler and the model options it needs. Wan predicts the flow velocity, so its
/// UniPCMultistepScheduler (bh2, order 2, flow sigmas, flow_shift 3.0) runs only with v-prediction.
/// </summary>
internal static class WanSchedulerDefaults
{
    /// <summary>
    /// The options a Wan model and its default scheduler run with. Null options take the model's defaults. When the
    /// default scheduler is built, options that leave <see cref="DiffusionModelOptions{T}.PredictionType"/> at its
    /// epsilon default are copied with the checkpoint's v-prediction, so customizing unrelated settings keeps working;
    /// the caller's instance is never changed. A caller-supplied scheduler keeps the caller's options as given.
    /// </summary>
    internal static DiffusionModelOptions<T> ResolveOptions<T>(
        DiffusionModelOptions<T>? options, INoiseScheduler<T>? scheduler, Func<DiffusionModelOptions<T>> createDefaults)
    {
        if (options is null)
            return createDefaults();
        if (scheduler is not null || options.PredictionType != DiffusionPredictionType.Epsilon)
            return options;
        return new DiffusionModelOptions<T>(options) { PredictionType = DiffusionPredictionType.VPrediction };
    }

    /// <summary>The checkpoint's UniPCMultistepScheduler for <paramref name="options"/>.</summary>
    internal static INoiseScheduler<T> CreateScheduler<T>(DiffusionModelOptions<T> options) =>
        new UniPCMultistepScheduler<T>(options.CreateSchedulerConfig(), solverOrder: 2, useFlowSigmas: true, flowShift: 3.0);
}
