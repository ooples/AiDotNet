using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Extensions.Telemetry;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Diffusion.Extensions;

/// <summary>
/// Model-specific inference extensions on <see cref="AiModelResult{T, TInput, TOutput}"/> for the
/// diffusion family (DDPM, LDM, Stable Diffusion, DiT, etc.). Part of #1836.
/// </summary>
/// <remarks>
/// See <see cref="AiDotNet.NeuralRadianceFields.Extensions.AiModelResultRadianceFieldExtensions"/>
/// for the full design rationale — extension methods live in the same assembly as
/// <see cref="AiModelResult{T, TInput, TOutput}"/> so they access internal <c>Model</c> without
/// exposing it, keeping IP-protection intact while giving callers discoverable domain APIs.
/// </remarks>
public static class AiModelResultDiffusionExtensions
{
    /// <summary>
    /// Generates new samples by iteratively denoising from random noise. Requires the underlying
    /// model to implement <see cref="IDiffusionModel{T}"/> (DDPM, LDM, DiT, etc.).
    /// </summary>
    /// <param name="result">The trained model result.</param>
    /// <param name="shape">Sample tensor shape (e.g. [batch, C, H, W]).</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or the model default.</param>
    /// <param name="seed">Optional RNG seed for reproducibility.</param>
    /// <returns>Generated samples.</returns>
    public static Tensor<T> Generate<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        int[] shape,
        int? numInferenceSteps = null,
        int? seed = null)
    {
        var model = RequireDiffusion(result, nameof(Generate));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (numInferenceSteps is <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        return AiModelResultInferenceTelemetry.TimeAndLog(
            result,
            nameof(Generate),
            () => model.Generate(shape, numInferenceSteps, seed),
            resultCount: StepCountForTelemetry(model, numInferenceSteps));
    }

    /// <summary>
    /// Predicts the noise present in a partially-noised sample at a given timestep. The
    /// underlying primitive of the reverse process — useful for guided/controlled sampling,
    /// custom schedulers, and diagnostic visualization.
    /// </summary>
    public static Tensor<T> PredictNoise<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        Tensor<T> noisySample,
        int timestep)
    {
        var model = RequireDiffusion(result, nameof(PredictNoise));
        if (noisySample is null) throw new ArgumentNullException(nameof(noisySample));
        if (timestep < 0) throw new ArgumentOutOfRangeException(nameof(timestep));
        return model.PredictNoise(noisySample, timestep);
    }

    /// <summary>
    /// Encodes an image tensor into the latent space of a latent-diffusion model
    /// (LDM / Stable Diffusion). Throws if the model isn't an <see cref="ILatentDiffusionModel{T}"/>.
    /// </summary>
    /// <param name="sampleMode">If true (default), sample from the VAE posterior; if false, return the mean.</param>
    public static Tensor<T> EncodeToLatent<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        Tensor<T> image,
        bool sampleMode = true)
    {
        var model = RequireLatentDiffusion(result, nameof(EncodeToLatent));
        if (image is null) throw new ArgumentNullException(nameof(image));
        return model.EncodeToLatent(image, sampleMode);
    }

    /// <summary>
    /// Decodes a latent tensor back into image pixels via the VAE decoder of a latent-diffusion
    /// model. Throws if the model isn't an <see cref="ILatentDiffusionModel{T}"/>.
    /// </summary>
    public static Tensor<T> DecodeFromLatent<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        Tensor<T> latent)
    {
        var model = RequireLatentDiffusion(result, nameof(DecodeFromLatent));
        if (latent is null) throw new ArgumentNullException(nameof(latent));
        return model.DecodeFromLatent(latent);
    }

    /// <summary>
    /// Async diffusion sampling — dispatches the atomic <see cref="IDiffusionModel{T}.Generate"/>
    /// call onto the thread pool so the caller isn't blocked. Progress is reported at 0.0
    /// before generation begins and 1.0 after it completes (per-step progress requires
    /// scheduler-aware overrides — the current <see cref="IDiffusionModel{T}"/> interface
    /// treats <c>Generate</c> as atomic).
    /// </summary>
    public static Task<Tensor<T>> GenerateAsync<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        int[] shape,
        int? numInferenceSteps = null,
        int? seed = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var model = RequireDiffusion(result, nameof(GenerateAsync));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (numInferenceSteps is <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        return Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            progress?.Report(0.0);
            var output = AiModelResultInferenceTelemetry.TimeAndLog(
                result,
                nameof(GenerateAsync),
                () => model.Generate(shape, numInferenceSteps, seed),
                resultCount: StepCountForTelemetry(model, numInferenceSteps));
            cancellationToken.ThrowIfCancellationRequested();
            progress?.Report(1.0);
            return output;
        }, cancellationToken);
    }

    /// <summary>
    /// Batched Generate: generates <paramref name="batchCount"/> independent samples. Omit the
    /// step count to use the configured or published schedule. Samples run in order because
    /// they share the model's scheduler.
    /// </summary>
    /// <remarks>
    /// A sample without a seed in <paramref name="seeds"/> gets its own, derived from the model's
    /// configured seed and the sample's position, so the samples differ and the batch can be
    /// repeated. The first sample uses the configured seed itself. Without a configured seed, the
    /// batch starts from the seed the model drew and recorded when it was created. Its first sample
    /// then differs from <c>Generate</c> without a seed, which uses a fixed one.
    /// </remarks>
    public static Tensor<T>[] GenerateBatch<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        int[] shape,
        int batchCount,
        int? numInferenceSteps = null,
        int[]? seeds = null)
    {
        var model = RequireDiffusion(result, nameof(GenerateBatch));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (batchCount <= 0) throw new ArgumentOutOfRangeException(nameof(batchCount));
        if (numInferenceSteps is <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        return AiModelResultInferenceTelemetry.TimeAndLog(result, nameof(GenerateBatch), () =>
        {
            var outputs = new Tensor<T>[batchCount];
            int baseSeed = BatchBaseSeed(model);
            for (int i = 0; i < batchCount; i++)
            {
                int seed = seeds is not null && i < seeds.Length ? seeds[i]
                    : i == 0 ? baseSeed : FitSeed.Derive(baseSeed, $"batch/{i}");
                outputs[i] = model.Generate(shape, numInferenceSteps, seed);
            }
            return outputs;
        }, resultCount: StepCountForTelemetry(model, numInferenceSteps));
    }

    private static int BatchBaseSeed<T>(IDiffusionModel<T> model)
        => model is DiffusionModelBase<T> diffusion
            ? diffusion.BatchBaseSeed
            : FitSeed.Choose((model as IRecordsUsedSeed)?.UsedSeed);

    // A third-party IDiffusionModel can choose its own default. Leave the metric absent
    // when that default is unknown, and preserve null in the call to the model.
    private static int? StepCountForTelemetry<T>(IDiffusionModel<T> model, int? requested)
        => model is DiffusionModelBase<T> diffusion ? diffusion.InferenceSteps(requested) : requested;

    private static IDiffusionModel<T> RequireDiffusion<T, TInput, TOutput>(
        AiModelResult<T, TInput, TOutput> result,
        string extensionName)
        => AiDotNet.Extensions.Capability.AiModelResultExtensionsCapabilityGate.Require<
            T, TInput, TOutput, IDiffusionModel<T>>(
            result,
            extensionName,
            $"AiDotNet.Interfaces.IDiffusionModel<{typeof(T).Name}>",
            hint: "(DDPM / LDM / DiT / Stable Diffusion).");

    private static ILatentDiffusionModel<T> RequireLatentDiffusion<T, TInput, TOutput>(
        AiModelResult<T, TInput, TOutput> result,
        string extensionName)
        => AiDotNet.Extensions.Capability.AiModelResultExtensionsCapabilityGate.Require<
            T, TInput, TOutput, ILatentDiffusionModel<T>>(
            result,
            extensionName,
            $"AiDotNet.Interfaces.ILatentDiffusionModel<{typeof(T).Name}>",
            hint: "(LDM / Stable Diffusion — non-latent DDPM doesn't have encode/decode).");
}
