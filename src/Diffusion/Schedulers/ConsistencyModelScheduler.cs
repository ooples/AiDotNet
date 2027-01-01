using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Consistency Model scheduler for single-step or few-step diffusion sampling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Consistency Models map any point on the probability flow ODE trajectory
/// directly to the trajectory's origin (the clean data). This allows single-step
/// generation, with optional multi-step refinement for higher quality.
/// </para>
/// <para>
/// <b>For Beginners:</b> Consistency models are the fastest type of diffusion model:
///
/// Normal diffusion: Start with noise, take 20-50 small steps to get a clean image
/// Consistency model: Start with noise, jump directly to the clean image in 1 step!
///
/// Key characteristics:
/// - Single-step generation possible (fastest diffusion method)
/// - Multi-step mode (2-4 steps) improves quality
/// - Maps noisy samples directly to clean data predictions
/// - Works with both distilled and directly trained consistency models
///
/// How multi-step consistency works:
/// 1. Start with pure noise at sigma_max
/// 2. Apply consistency function → get approximate clean image
/// 3. Add noise back at a lower sigma level
/// 4. Apply consistency function again → better clean image
/// 5. Repeat for desired number of steps
///
/// This "denoise-then-add-noise" cycle progressively refines the output.
/// </para>
/// <para>
/// <b>Reference:</b> Song et al., "Consistency Models", ICML 2023
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class ConsistencyModelScheduler<T> : NoiseSchedulerBase<T>, INoiseSchedulerInputScaling<T>
{
    /// <inheritdoc />
    private protected override bool UsesStandardForwardDiffusion => false;
    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _sigmas;
    private readonly Random _random;
    private readonly double _sigmaMin;
    private readonly double _sigmaMax;

    /// <summary>
    /// Initializes a new instance of the Consistency Model scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler.</param>
    /// <param name="sigmaMin">Minimum sigma (noise level). Default: 0.002.</param>
    /// <param name="sigmaMax">Maximum sigma (noise level). Default: 80.0, per Song et al. 2023
    /// "Consistency Models" (used for CIFAR-10, ImageNet 64x64, and LSUN benchmarks).</param>
    /// <param name="seed">Optional random seed for multi-step noise injection.</param>
    public ConsistencyModelScheduler(
        SchedulerConfig<T> config,
        double sigmaMin = 0.002,
        double sigmaMax = 80.0,
        int? seed = null) : base(config)
    {
        _sigmaMin = sigmaMin;
        _sigmaMax = sigmaMax;
        _random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc />
    public override void SetTimesteps(int inferenceSteps)
    {
        base.SetTimesteps(inferenceSteps);
        ComputeSigmas(inferenceSteps);
    }

    /// <inheritdoc />
    private protected override void RestoreScheduleFromTimesteps() => ComputeSigmas(Timesteps.Length);

    /// <inheritdoc />
    /// <remarks>Sampling starts from x = sigma_max z (Song et al. 2023, Algorithm 1; diffusers' <c>init_noise_sigma</c>).</remarks>
    public T InitialNoiseSigma => _sigmas is { Length: > 0 }
        ? _sigmas[0]
        : throw new InvalidOperationException("Call SetTimesteps() before requesting the initial noise scale.");

    /// <inheritdoc />
    /// <remarks>
    /// The consistency function f(x, sigma) takes the sigma-space sample itself (its c_in preconditioning is part of
    /// the model), so the sample is returned unchanged.
    /// </remarks>
    public Tensor<T> ScaleModelInput(Tensor<T> sample, int timestep)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        if (_sigmas is null)
            throw new InvalidOperationException("Call SetTimesteps() before scaling the model input.");
        return sample;
    }

    /// <summary>
    /// The noise level of integer timestep <paramref name="timestep"/>: its inference sigma when it is on the active
    /// grid (the level <see cref="Step"/> uses), else the geometric level
    /// exp(ln sigma_min + t / (T - 1) (ln sigma_max - ln sigma_min)) of the same sigma_min..sigma_max range.
    /// </summary>
    private double SigmaOf(int timestep)
    {
        if (_sigmas is { } sigmas)
        {
            int index = Array.IndexOf(Timesteps, timestep);
            if (index >= 0 && index < sigmas.Length - 1)
                return NumOps.ToDouble(sigmas[index]);
        }

        int last = Config.TrainTimesteps - 1;
        if (last <= 0)
            return _sigmaMax;
        double position = (double)Math.Max(0, Math.Min(timestep, last)) / last;
        double logSigmaMin = Math.Log(_sigmaMin);
        return Math.Exp(logSigmaMin + (position * (Math.Log(_sigmaMax) - logSigmaMin)));
    }

    /// <inheritdoc />
    /// <remarks>
    /// 1 / (1 + sigma^2) at the scheduler's own noise level: the variance-preserving view of the sigma-space sample
    /// x_0 + sigma n that <see cref="Step"/> consumes, so dividing <see cref="AddNoise"/>'s output by
    /// sqrt(alpha_cumprod) recovers exactly that sample.
    /// </remarks>
    public override T GetAlphaCumulativeProduct(int timestep)
    {
        if (timestep < 0 || timestep >= Config.TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep),
                $"Timestep must be between 0 and {Config.TrainTimesteps - 1}.");
        double sigma = SigmaOf(timestep);
        return NumOps.FromDouble(1.0 / (1.0 + (sigma * sigma)));
    }

    /// <inheritdoc />
    /// <remarks>
    /// The variance-preserving sample (x_0 + sigma n) / sqrt(1 + sigma^2) at the noise level <see cref="Step"/> uses
    /// for <paramref name="timestep"/>, as every sigma-space scheduler reports its forward process.
    /// </remarks>
    public override Vector<T> AddNoise(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        if (originalSample is null) throw new ArgumentNullException(nameof(originalSample));
        if (noise is null) throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));
        if (timestep < 0 || timestep >= Config.TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep));
        double sigma = SigmaOf(timestep);
        var sigmaSpace = Engine.Add(originalSample, Engine.Multiply(noise, NumOps.FromDouble(sigma)));
        return Engine.Multiply(sigmaSpace, NumOps.FromDouble(1.0 / Math.Sqrt(1.0 + (sigma * sigma))));
    }

    /// <summary>
    /// Computes sigma schedule for consistency model multi-step sampling.
    /// Uses a geometrically-spaced sigma schedule from sigma_max to sigma_min.
    /// </summary>
    private void ComputeSigmas(int inferenceSteps)
    {
        _sigmas = new Vector<T>(inferenceSteps + 1);

        if (inferenceSteps == 1)
        {
            _sigmas[0] = NumOps.FromDouble(_sigmaMax);
            _sigmas[1] = NumOps.FromDouble(_sigmaMin);
            return;
        }

        _sigmas = GeometricSigmas(inferenceSteps, _sigmaMax, _sigmaMin);
    }

    /// <summary>
    /// Geometrically-spaced sigmas exp(log sigma_max + (i / (n - 1)) (log sigma_min - log sigma_max)), i = 0..n-1,
    /// then a final sigma_min (n &gt;= 2).
    /// </summary>
    /// <remarks>
    /// Built in double and rounded to T once, like the loop it replaced: a Half linspace of the logs followed by a
    /// Half exp compounds several roundings into the sigmas.
    /// </remarks>
    internal static Vector<T> GeometricSigmas(int inferenceSteps, double sigmaMax, double sigmaMin)
    {
        var engine = AiDotNetEngine.Current;
        double logSigmaMax = Math.Log(sigmaMax);
        double logSigmaMin = Math.Log(sigmaMin);
        var t = engine.TensorDivideScalar(engine.TensorArange<double>(0, inferenceSteps, 1), (double)(inferenceSteps - 1));
        var logSigmas = engine.TensorAddScalar(engine.TensorMultiplyScalar(t, logSigmaMin - logSigmaMax), logSigmaMax);
        var sigmas = engine.TensorConcatenate(new[] { engine.TensorExp(logSigmas), new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { sigmaMin })) }, 0);
        return sigmas.Cast<T>().ToVector();
    }

    /// <summary>
    /// Performs one consistency model denoising step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The consistency model step:
    /// 1. Apply the consistency function to get x_0 prediction
    /// 2. If not the last step, add noise at the next sigma level
    /// 3. This creates the input for the next consistency function call
    /// </para>
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        if (_sigmas == null)
            throw new InvalidOperationException("Sigmas not initialized. Call SetTimesteps() before Step().");

        int stepIndex = FindTimestepIndex(timestep);
        T sigma = _sigmas[stepIndex];
        T sigmaNext = _sigmas[stepIndex + 1];

        // The consistency model output IS the predicted clean sample x_0
        // (consistency models are trained to directly output x_0)
        Vector<T> predOriginal;

        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                predOriginal = modelOutput;
                break;

            case DiffusionPredictionType.VPrediction:
                // The sample is in sigma space: x0 = sample / (sigma^2 + 1) - v sigma / sqrt(sigma^2 + 1).
                predOriginal = SchedulerTensorOps.SigmaSpaceVPredictionToSample(modelOutput, sample, sigma);
                break;

            default: // Epsilon
                var scaledNoise = Engine.Multiply(modelOutput, sigma);
                predOriginal = Engine.Subtract(sample, scaledNoise);
                break;
        }

        predOriginal = ClipSampleIfNeeded(predOriginal);

        double sigmaNextDbl = NumOps.ToDouble(sigmaNext);

        // If this is the last step (sigma_next ≈ sigma_min), return the clean prediction
        if (sigmaNextDbl <= _sigmaMin + 1e-10)
        {
            return predOriginal;
        }

        // Multi-step: re-noise to sigma_next (Song et al. 2023, Algorithm 1):
        // x_next = f(x, sigma) + sqrt(sigma_next^2 - sigma_min^2) z
        var stepNoise = noise ?? GenerateNoise(sample.Length);
        double noiseScale = Math.Sqrt(Math.Max(0.0, sigmaNextDbl * sigmaNextDbl - _sigmaMin * _sigmaMin));
        var noisedSample = Engine.Add(predOriginal, Engine.Multiply(stepNoise, NumOps.FromDouble(noiseScale)));

        return noisedSample;
    }

    private Vector<T> GenerateNoise(int length)
    {
        var result = SeededNoiseTensors.StandardNormalVector<T>(length, _random);

        return result;
    }

    private int FindTimestepIndex(int timestep)
    {
        var timesteps = Timesteps;
        for (int i = 0; i < timesteps.Length; i++)
        {
            if (timesteps[i] == timestep)
                return i;
        }

        int closestIdx = 0;
        int closestDist = Math.Abs(timesteps[0] - timestep);
        for (int i = 1; i < timesteps.Length; i++)
        {
            int dist = Math.Abs(timesteps[i] - timestep);
            if (dist < closestDist)
            {
                closestDist = dist;
                closestIdx = i;
            }
        }

        return closestIdx;
    }

    /// <summary>
    /// Creates a Consistency Model scheduler with default settings.
    /// </summary>
    public static ConsistencyModelScheduler<T> CreateDefault(int? seed = null)
    {
        return new ConsistencyModelScheduler<T>(SchedulerConfig<T>.CreateDefault(), seed: seed);
    }
}
