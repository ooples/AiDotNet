using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Euler discrete scheduler for diffusion model sampling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Euler scheduler implements first-order ODE solving for diffusion sampling.
/// It uses Euler's method to solve the probability flow ODE, providing fast
/// deterministic sampling with good quality at moderate step counts (20-50 steps).
/// </para>
/// <para>
/// <b>For Beginners:</b> The Euler scheduler is one of the most popular sampling methods.
///
/// Imagine you're navigating from point A (pure noise) to point B (clean image):
/// - DDPM: Takes tiny, cautious steps with some randomness
/// - Euler: Uses calculus (ODE solving) to take direct, efficient steps
///
/// Key characteristics:
/// - Deterministic: Same seed always produces the same result
/// - Fast convergence: Good results in 20-50 steps
/// - Simple and efficient: Low computational overhead per step
/// - Widely used in Stable Diffusion UIs (often called "Euler" or "Euler a")
///
/// The Euler method converts sigma (noise level) at each step and predicts
/// the "derivative" of the denoising trajectory, then takes a step along it.
/// </para>
/// <para>
/// <b>Reference:</b> Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models", NeurIPS 2022
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class EulerDiscreteScheduler<T> : NoiseSchedulerBase<T>, INoiseSchedulerInputScaling<T>, IContinuousModelTimesteps
{
    /// <inheritdoc />
    /// <remarks>diffusers keeps this scheduler's linspace timesteps fractional and interpolates sigma.</remarks>
    private protected override bool InterpolatesFractionalTimesteps => true;

    /// <summary>
    /// Sigma values (noise levels) for each inference timestep.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _sigmas;

    /// <summary>
    /// Initializes a new instance of the Euler discrete scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler including beta schedule parameters.</param>
    /// <exception cref="ArgumentNullException">Thrown when config is null.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create an Euler scheduler for efficient deterministic sampling.
    /// Works best with 20-50 inference steps.
    /// </para>
    /// <example>
    /// <code>
    /// var config = SchedulerConfig&lt;double&gt;.CreateStableDiffusion();
    /// var scheduler = new EulerDiscreteScheduler&lt;double&gt;(config);
    /// scheduler.SetTimesteps(30);
    /// </code>
    /// </example>
    /// </remarks>
    public EulerDiscreteScheduler(SchedulerConfig<T> config) : base(config)
    {
    }

    /// <summary>
    /// Initializes an Euler discrete scheduler with Karras et al. (2022) noise levels, as diffusers'
    /// <c>EulerDiscreteScheduler(use_karras_sigmas=True, sigma_min, sigma_max, timestep_type)</c>.
    /// </summary>
    /// <param name="config">Configuration for the scheduler including beta schedule parameters.</param>
    /// <param name="useKarrasSigmas">
    /// True: the inference noise levels are <c>(sigma_max^(1/7) + ramp (sigma_min^(1/7) - sigma_max^(1/7)))^7</c> for
    /// <c>ramp = linspace(0, 1, N)</c> (diffusers' <c>use_karras_sigmas</c>). False: the training table's levels at the
    /// spaced timesteps, as <see cref="EulerDiscreteScheduler{T}(SchedulerConfig{T})"/>.
    /// </param>
    /// <param name="sigmaMin">diffusers' <c>sigma_min</c>; null takes the spaced schedule's lowest level.</param>
    /// <param name="sigmaMax">diffusers' <c>sigma_max</c>; null takes the spaced schedule's highest level.</param>
    /// <param name="continuousTimesteps">
    /// diffusers' <c>timestep_type="continuous"</c>: with v-prediction the denoiser embeds <c>0.25 ln(sigma)</c> (EDM's
    /// c_noise, as Stable Video Diffusion's UNet does) instead of the discrete timestep of the noise level.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">A noise level is not positive and finite, or sigma_min exceeds sigma_max.</exception>
    public EulerDiscreteScheduler(
        SchedulerConfig<T> config, bool useKarrasSigmas, double? sigmaMin = null, double? sigmaMax = null,
        bool continuousTimesteps = false)
        : base(config)
    {
        if (sigmaMin is double min && (!(min > 0) || double.IsInfinity(min)))
            throw new ArgumentOutOfRangeException(nameof(sigmaMin), min, "sigma_min must be a positive finite number.");
        if (sigmaMax is double max && (!(max > 0) || double.IsInfinity(max)))
            throw new ArgumentOutOfRangeException(nameof(sigmaMax), max, "sigma_max must be a positive finite number.");
        if (sigmaMin is double lo && sigmaMax is double hi && lo > hi)
            throw new ArgumentOutOfRangeException(nameof(sigmaMin), lo, "sigma_min must not exceed sigma_max.");
        _useKarrasSigmas = useKarrasSigmas;
        _sigmaMin = sigmaMin;
        _sigmaMax = sigmaMax;
        _continuousTimesteps = continuousTimesteps;
    }

    /// <summary>diffusers' <c>use_karras_sigmas</c>.</summary>
    private readonly bool _useKarrasSigmas;

    /// <summary>diffusers' <c>sigma_min</c>, or null for the spaced schedule's lowest level.</summary>
    private readonly double? _sigmaMin;

    /// <summary>diffusers' <c>sigma_max</c>, or null for the spaced schedule's highest level.</summary>
    private readonly double? _sigmaMax;

    /// <summary>diffusers' <c>timestep_type="continuous"</c>.</summary>
    private readonly bool _continuousTimesteps;

    /// <summary>The Karras exponent rho of diffusers' <c>_convert_to_karras</c>.</summary>
    private const double KarrasRho = 7.0;

    /// <summary>
    /// Sets up the inference timesteps and computes sigma schedule.
    /// </summary>
    /// <param name="inferenceSteps">Number of denoising steps to use during inference.</param>
    public override void SetTimesteps(int inferenceSteps)
    {
        var previous = Grid;
        base.SetTimesteps(inferenceSteps);
        if (_useKarrasSigmas)
        {
            try
            {
                SetKarrasSchedule(inferenceSteps);
            }
            catch (ArgumentException)
            {
                // The noise levels still belong to the previous schedule, so its timesteps must too.
                Grid = previous;
                throw;
            }

            return;
        }

        RestoreScheduleFromTimesteps();
    }

    /// <summary>
    /// diffusers' <c>set_timesteps</c> with <c>use_karras_sigmas</c>: the spaced schedule's levels (interpolated from
    /// the training table) give the default range, <c>_convert_to_karras</c> spaces N levels from sigma_max down to
    /// sigma_min, and a final 0 follows. Each level gets an integer timestep, its discrete timestep
    /// (<c>_sigma_to_t</c>) rounded and kept strictly decreasing, so the steps can be told apart.
    /// </summary>
    private void SetKarrasSchedule(int inferenceSteps)
    {
        int n = inferenceSteps;
        var spaced = ComputeTimestepSigmas();
        double sigmaMax = _sigmaMax ?? NumOps.ToDouble(spaced[0]);
        double sigmaMin = _sigmaMin ?? NumOps.ToDouble(spaced[n - 1]);
        if (sigmaMin > sigmaMax || (n > 1 && sigmaMin == sigmaMax))
            throw new ArgumentException("Resolved sigma_min must be below sigma_max for multi-step Karras sampling.");
        double maxInv = Math.Pow(sigmaMax, 1.0 / KarrasRho);
        double minInv = Math.Pow(sigmaMin, 1.0 / KarrasRho);
        var levels = new double[n + 1];
        var timesteps = new int[n];
        int last = TrainTimesteps - 1;
        for (int i = 0; i < n; i++)
        {
            double ramp = n == 1 ? 0.0 : (double)i / (n - 1);
            double sigma = Math.Pow(maxInv + (ramp * (minInv - maxInv)), KarrasRho);
            levels[i] = sigma;
            int t = (int)Math.Round(DiscreteTimestep(sigma), MidpointRounding.ToEven);
            if (i > 0) t = Math.Min(t, timesteps[i - 1] - 1);
            // A rounded label is only a lookup key. Leave a distinct lower key for each remaining step.
            timesteps[i] = Math.Max(n - i - 1, Math.Min(last, t));
        }

        SetTimestepArray(timesteps);
        _sigmas = new Tensor<double>(levels, new[] { n + 1 }).Cast<T>().ToVector();
    }

    /// <summary>
    /// diffusers' <c>_sigma_to_t</c>: the fractional training timestep of noise level <paramref name="sigma"/>, by
    /// linear interpolation in log sigma over the training table, clamped to its ends.
    /// </summary>
    private double DiscreteTimestep(double sigma)
    {
        int count = AlphasCumulativeProduct.Length;
        double logSigma = Math.Log(Math.Max(sigma, 1e-10));
        int low = -1;
        for (int i = 0; i < count; i++)
        {
            if (logSigma - TableLogSigma(i) >= 0) low = i;
        }

        // cumsum(dists >= 0).argmax(): the last index with log_sigma >= log_sigmas[i] (0 when there is none).
        low = Math.Min(Math.Max(low, 0), count - 2);
        int high = low + 1;
        double lowLog = TableLogSigma(low);
        double highLog = TableLogSigma(high);
        double w = Math.Max(0.0, Math.Min(1.0, (lowLog - logSigma) / (lowLog - highLog)));
        return ((1.0 - w) * low) + (w * high);
    }

    private double TableLogSigma(int timestep)
    {
        double a = NumOps.ToDouble(AlphasCumulativeProduct[timestep]);
        return Math.Log(Math.Sqrt((1.0 - a) / a));
    }

    /// <inheritdoc />
    /// <remarks>
    /// With <c>timestep_type="continuous"</c> and v-prediction, <c>0.25 ln(sigma)</c>; with Karras levels otherwise,
    /// the level's fractional discrete timestep; otherwise the integer timestep itself.
    /// </remarks>
    double IContinuousModelTimesteps.ModelTimestep(int timestep)
    {
        double sigma = SigmaOf(timestep);
        if (ContinuousType) return 0.25 * Math.Log(sigma);
        return _useKarrasSigmas ? DiscreteTimestep(sigma) : timestep;
    }

    /// <inheritdoc />
    bool IContinuousModelTimesteps.HasContinuousModelTimesteps => _useKarrasSigmas || ContinuousType;

    double IContinuousModelTimesteps.TrainingModelTimestep(int timestep)
        => ContinuousType ? 0.25 * TableLogSigma(timestep) : timestep;

    internal T TrainingAlpha(int timestep) => base.GetAlphaCumulativeProduct(timestep);

    internal override Vector<T> AddNoiseOnSchedule(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        if (!_useKarrasSigmas) return base.AddNoiseOnSchedule(originalSample, noise, timestep);
        if (originalSample is null) throw new ArgumentNullException(nameof(originalSample));
        if (noise is null) throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));
        if (timestep < 0 || timestep >= TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep));
        return Engine.Add(originalSample, Engine.Multiply(noise, NumOps.FromDouble(SigmaOf(timestep))));
    }

    /// <inheritdoc />
    /// <remarks>
    /// With Karras noise levels, <c>1 / (1 + sigma^2)</c> of the level <see cref="ScaleModelInput"/> uses, so the
    /// variance-preserving view and the input scaling agree on and off the inference grid.
    /// </remarks>
    public override T GetAlphaCumulativeProduct(int timestep)
    {
        if (!_useKarrasSigmas) return base.GetAlphaCumulativeProduct(timestep);
        if (timestep < 0 || timestep >= TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep));
        double sigma = SigmaOf(timestep);
        return NumOps.FromDouble(1.0 / (1.0 + (sigma * sigma)));
    }

    /// <summary>diffusers' continuous timesteps apply to v-prediction only.</summary>
    private bool ContinuousType => _continuousTimesteps && Config.PredictionType == DiffusionPredictionType.VPrediction;

    /// <summary>
    /// The noise level of <paramref name="timestep"/>: its inference level when it is on the Karras grid, otherwise the
    /// training table's (a training step draws any timestep).
    /// </summary>
    private double SigmaOf(int timestep)
    {
        if (_useKarrasSigmas && _sigmas is not null)
        {
            int index = Array.IndexOf(Timesteps, timestep);
            if (index >= 0) return NumOps.ToDouble(_sigmas[index]);
        }

        if (!_useKarrasSigmas && _sigmas is not null && Timesteps.Length > 0)
            return NumOps.ToDouble(_sigmas[FindTimestepIndex(timestep)]);
        int last = AlphasCumulativeProduct.Length - 1;
        return Math.Exp(TableLogSigma(Math.Max(0, Math.Min(timestep, last))));
    }

    /// <inheritdoc />
    private protected override void RestoreScheduleFromTimesteps()
    {
        if (_useKarrasSigmas)
        {
            // The saved timesteps are the Karras grid's; the default range comes from the spaced grid, rebuilt here.
            int n = Timesteps.Length;
            base.SetTimesteps(n);
            SetKarrasSchedule(n);
            return;
        }

        ComputeSigmas();
    }

    /// <inheritdoc />
    public T InitialNoiseSigma => SchedulerTensorOps.SigmaSpaceInitialNoiseSigma(_sigmas, Config.TimestepSpacing);

    /// <inheritdoc />
    public Tensor<T> ScaleModelInput(Tensor<T> sample, int timestep)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        if (_sigmas is null && !_useKarrasSigmas)
            throw new InvalidOperationException("Call SetTimesteps() before scaling the model input.");
        if (timestep < 0 || timestep >= TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep));
        T sigma = _useKarrasSigmas ? NumOps.FromDouble(SigmaOf(timestep)) : _sigmas![FindTimestepIndex(timestep)];
        T denominator = NumOps.Sqrt(NumOps.Add(NumOps.Multiply(sigma, sigma), NumOps.One));
        return Engine.TensorMultiplyScalar(sample, NumOps.Divide(NumOps.One, denominator));
    }

    /// <summary>
    /// Computes sigma values from the alpha cumulative product schedule.
    /// </summary>
    /// <remarks>
    /// sigma_t = sqrt((1 - alpha_cumprod_t) / alpha_cumprod_t)
    /// This converts the alpha schedule to a noise level schedule used by Euler methods.
    /// </remarks>
    private void ComputeSigmas()
    {
        _sigmas = ComputeTimestepSigmas();
    }

    /// <summary>
    /// Performs one Euler discrete denoising step.
    /// </summary>
    /// <param name="modelOutput">The model's noise prediction.</param>
    /// <param name="timestep">The current timestep in the diffusion process.</param>
    /// <param name="sample">The current noisy sample.</param>
    /// <param name="eta">Not used in deterministic Euler. Included for interface compatibility.</param>
    /// <param name="noise">Not used in deterministic Euler. Included for interface compatibility.</param>
    /// <returns>The denoised sample for the previous timestep.</returns>
    /// <remarks>
    /// <para>
    /// Euler discrete step:
    /// 1. Convert model output to "derivative" (d) of the ODE
    /// 2. Compute step size: dt = sigma_{t-1} - sigma_t
    /// 3. Take Euler step: x_{t-1} = x_t + d * dt
    /// </para>
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        if (_sigmas == null)
            throw new InvalidOperationException("Sigmas not initialized. Call SetTimesteps() before Step().");

        // Find the index of the current timestep in the schedule
        int stepIndex = FindTimestepIndex(timestep);
        T sigma = _sigmas[stepIndex];
        T sigmaNext = _sigmas[stepIndex + 1];
        T dt = NumOps.Subtract(sigmaNext, sigma);

        // Fused single-pass path when sample clipping is not active (1 allocation instead of 4-7).
        if (!Config.ClipSample && SchedulerTensorOps.CanUseFusedLinearCombine<T>())
        {
            switch (Config.PredictionType)
            {
                case DiffusionPredictionType.Sample:
                {
                    T dtOverSigma = NumOps.Divide(dt, sigma);
                    return SchedulerTensorOps.LinearCombine2(
                        sample, NumOps.Add(NumOps.One, dtOverSigma),
                        modelOutput, NumOps.Negate(dtOverSigma));
                }

                case DiffusionPredictionType.VPrediction:
                {
                    T sigmaSqPlusOne = NumOps.Add(NumOps.Multiply(sigma, sigma), NumOps.One);
                    T cSample = NumOps.Add(NumOps.One, NumOps.Divide(NumOps.Multiply(dt, sigma), sigmaSqPlusOne));
                    T cModel = NumOps.Divide(dt, NumOps.Sqrt(sigmaSqPlusOne));
                    return SchedulerTensorOps.LinearCombine2(sample, cSample, modelOutput, cModel);
                }

                default: // Epsilon: d = eps, x_{t-1} = x_t + dt * eps
                    return SchedulerTensorOps.LinearCombine2(sample, NumOps.One, modelOutput, dt);
            }
        }

        // Convert model output to denoised prediction based on prediction type
        Vector<T> predOriginal;
        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                predOriginal = modelOutput;
                break;

            case DiffusionPredictionType.VPrediction:
                // The sample lives in sigma space (x_t / sqrt(alpha_cumprod)), so as in diffusers
                // x0 = sample / (sigma^2 + 1) - v * sigma / sqrt(sigma^2 + 1).
                T sigmaSqPlusOne = NumOps.Add(NumOps.Multiply(sigma, sigma), NumOps.One);
                var vX0 = Engine.Divide(sample, sigmaSqPlusOne);
                var vEps = Engine.Multiply(modelOutput, NumOps.Divide(sigma, NumOps.Sqrt(sigmaSqPlusOne)));
                predOriginal = Engine.Subtract(vX0, vEps);
                break;

            default: // Epsilon
                // x_0 = (sample - sigma * eps) / ... using the Karras formulation:
                // d = (sample - pred_original) / sigma
                // For epsilon prediction: pred_original = sample - sigma * eps
                var scaledNoise = Engine.Multiply(modelOutput, sigma);
                predOriginal = Engine.Subtract(sample, scaledNoise);
                break;
        }

        predOriginal = ClipSampleIfNeeded(predOriginal);

        // Compute the "derivative" d = (x_t - pred_x_0) / sigma_t
        var derivative = Engine.Subtract(sample, predOriginal);
        derivative = Engine.Divide(derivative, sigma);

        // Euler step: x_{t-1} = x_t + d * (sigma_{t-1} - sigma_t)
        var step = Engine.Multiply(derivative, dt);
        var prevSample = Engine.Add(sample, step);

        return prevSample;
    }

    /// <summary>
    /// Finds the index of a timestep in the current schedule.
    /// </summary>
    private int FindTimestepIndex(int timestep)
    {
        var timesteps = Timesteps;
        for (int i = 0; i < timesteps.Length; i++)
        {
            if (timesteps[i] == timestep)
                return i;
        }

        // Fall back to closest timestep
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
}
