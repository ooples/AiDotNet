using System;
using System.Threading;
using System.Threading.Tasks;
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
    /// <param name="numInferenceSteps">Denoising steps; more = higher quality (typical 20–200).</param>
    /// <param name="seed">Optional RNG seed for reproducibility.</param>
    /// <returns>Generated samples.</returns>
    public static Tensor<T> Generate<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        int[] shape,
        int numInferenceSteps = 50,
        int? seed = null)
    {
        var model = RequireDiffusion(result, nameof(Generate));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (numInferenceSteps <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        return AiDotNet.Extensions.Telemetry.AiModelResultInferenceTelemetry.TimeAndLog(
            result,
            nameof(Generate),
            () => model.Generate(shape, numInferenceSteps, seed),
            resultCount: numInferenceSteps);
    }

    /// <summary>Generates an image from a prompt with a built text-to-image model.</summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <typeparam name="TInput">The input type of the build.</typeparam>
    /// <typeparam name="TOutput">The output type of the build.</typeparam>
    /// <param name="result">The build result.</param>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Width of the image.</param>
    /// <param name="height">Height of the image.</param>
    /// <param name="numInferenceSteps">Number of denoising steps, or null for the options' or the published number.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale, or null for the model's default.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    /// <exception cref="InvalidOperationException">The model is not a latent diffusion model, or has no text encoder.</exception>
    public static Tensor<T> GenerateFromText<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        string prompt,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var model = RequireLatentDiffusion(result, nameof(GenerateFromText));
        if (prompt is null) throw new ArgumentNullException(nameof(prompt));
        if (numInferenceSteps <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        return AiDotNet.Extensions.Telemetry.AiModelResultInferenceTelemetry.TimeAndLog(
            result,
            nameof(GenerateFromText),
            () => model.GenerateFromText(prompt, negativePrompt, width, height, numInferenceSteps, guidanceScale, seed),
            resultCount: numInferenceSteps ?? (model as LatentDiffusionModelBase<T>)?.InferenceSteps(null) ?? 1);
    }

    /// <summary>
    /// Generates an image from a prompt and other images with a built model: inpainting with a source image and a mask, editing
    /// with a source image.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <typeparam name="TInput">The input type of the build.</typeparam>
    /// <typeparam name="TOutput">The output type of the build.</typeparam>
    /// <param name="result">The build result.</param>
    /// <param name="images">The images the model reads.</param>
    /// <param name="prompt">The text prompt, or the edit instruction.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="numInferenceSteps">Number of denoising steps, or null for the options' or the published number.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale, or null for the model's default.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    /// <exception cref="InvalidOperationException">The model is not a latent diffusion model, or has no text encoder.</exception>
    /// <exception cref="ArgumentException">An image is missing, or the model does not read one that is set.</exception>
    public static Tensor<T> GenerateFromImages<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        DiffusionImageConditions<T> images,
        string prompt,
        string? negativePrompt = null,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        var model = RequireLatentDiffusion(result, nameof(GenerateFromImages)) as LatentDiffusionModelBase<T>
            ?? throw new InvalidOperationException($"{nameof(GenerateFromImages)} needs a model based on {nameof(LatentDiffusionModelBase<T>)}.");
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (prompt is null) throw new ArgumentNullException(nameof(prompt));
        if (numInferenceSteps <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        return AiDotNet.Extensions.Telemetry.AiModelResultInferenceTelemetry.TimeAndLog(
            result,
            nameof(GenerateFromImages),
            () => model.GenerateFromImages(images, prompt, negativePrompt, numInferenceSteps, guidanceScale, seed),
            resultCount: model.InferenceSteps(numInferenceSteps));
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
        int numInferenceSteps = 50,
        int? seed = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var model = RequireDiffusion(result, nameof(GenerateAsync));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (numInferenceSteps <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        return Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            progress?.Report(0.0);
            var output = model.Generate(shape, numInferenceSteps, seed);
            cancellationToken.ThrowIfCancellationRequested();
            progress?.Report(1.0);
            return output;
        }, cancellationToken);
    }

    /// <summary>
    /// Batched Generate: generates <paramref name="batchCount"/> independent samples. Each
    /// sample can carry its own seed for diversity (or leave <paramref name="seeds"/> null
    /// for random). Samples run in parallel on the thread pool since each Generate call is
    /// independent — no shared scheduler / model-mutating state.
    /// </summary>
    public static Tensor<T>[] GenerateBatch<T, TInput, TOutput>(
        this AiModelResult<T, TInput, TOutput> result,
        int[] shape,
        int batchCount,
        int numInferenceSteps = 50,
        int[]? seeds = null)
    {
        var model = RequireDiffusion(result, nameof(GenerateBatch));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (batchCount <= 0) throw new ArgumentOutOfRangeException(nameof(batchCount));
        if (numInferenceSteps <= 0) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        var outputs = new Tensor<T>[batchCount];
        System.Threading.Tasks.Parallel.For(0, batchCount, i =>
        {
            int? seed = seeds is not null && i < seeds.Length ? seeds[i] : (int?)null;
            outputs[i] = model.Generate(shape, numInferenceSteps, seed);
        });
        return outputs;
    }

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
