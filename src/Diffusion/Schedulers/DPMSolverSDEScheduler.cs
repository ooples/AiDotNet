using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// DPM++ 2M SDE scheduler — stochastic variant of DPM-Solver++ multistep.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DPM++ 2M SDE adds stochastic noise injection to the DPM-Solver++ 2M method.
/// This creates more diverse outputs while maintaining the efficiency of the
/// deterministic variant. The SDE formulation adds controlled randomness at each step.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the "SDE Karras" sampler popular in Stable Diffusion UIs:
///
/// - DPM++ 2M: Fast, deterministic, same seed = same image
/// - DPM++ 2M SDE: Adds slight randomness for more creative/diverse results
///
/// Key characteristics:
/// - Stochastic: Adds controlled noise at each step
/// - Two-step method with previous derivative memory
/// - Popular in community UIs (often labeled "DPM++ 2M SDE Karras")
/// - Good diversity-quality tradeoff
/// - Works well with 20-30 steps
///
/// The SDE noise strength is controlled by the eta parameter.
/// Higher eta = more stochastic = more diverse but potentially lower quality.
/// </para>
/// <para>
/// <b>Reference:</b> Lu et al., "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models", NeurIPS 2022
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class DPMSolverSDEScheduler<T> : NoiseSchedulerBase<T>, INoiseSchedulerInputScaling<T>
{
    /// <inheritdoc />
    /// <remarks>diffusers keeps this scheduler's linspace timesteps fractional and interpolates sigma.</remarks>
    private protected override bool InterpolatesFractionalTimesteps => true;

    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _sigmas;
    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _previousDenoised;
    private double _previousH = double.NaN;
    private readonly Random _random;

    /// <summary>
    /// Initializes a new instance of the DPM++ 2M SDE scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler.</param>
    /// <param name="seed">Optional random seed for reproducible stochastic sampling.</param>
    public DPMSolverSDEScheduler(SchedulerConfig<T> config, int? seed = null) : base(config)
    {
        _random = seed.HasValue ? Tensors.Helpers.RandomHelper.CreateSeededRandom(seed.Value) : Tensors.Helpers.RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc />
    public override void SetTimesteps(int inferenceSteps)
    {
        base.SetTimesteps(inferenceSteps);
        RestoreScheduleFromTimesteps();
    }

    /// <inheritdoc />
    private protected override void RestoreScheduleFromTimesteps()
    {
        ComputeSigmas();
        _previousDenoised = null;
        _previousH = double.NaN;
    }

    /// <inheritdoc />
    /// <remarks>The sample lives in k-diffusion sigma space, so unit Gaussian noise is scaled to sigma_max.</remarks>
    public T InitialNoiseSigma => SchedulerTensorOps.SigmaSpaceInitialNoiseSigma(_sigmas, Config.TimestepSpacing);

    /// <inheritdoc />
    /// <remarks>Returns sample / sqrt(sigma_t^2 + 1), the variance-preserving input the denoiser was trained on.</remarks>
    public Tensor<T> ScaleModelInput(Tensor<T> sample, int timestep)
        => SchedulerTensorOps.ScaleSigmaSpaceModelInput(sample, _sigmas, timestep, TrainTimesteps, FindTimestepIndex);

    private void ComputeSigmas()
    {
        _sigmas = ComputeTimestepSigmas();
    }

    /// <summary>
    /// Performs one DPM++ 2M SDE denoising step (k-diffusion <c>sample_dpmpp_2m_sde</c>, midpoint solver).
    /// </summary>
    /// <param name="modelOutput">The denoiser's output for <see cref="ScaleModelInput"/> of the sample.</param>
    /// <param name="timestep">The current timestep.</param>
    /// <param name="sample">The current sigma-space sample.</param>
    /// <param name="eta">
    /// The SDE strength: 0 is the deterministic DPM-Solver++(2M) ODE step, 1 the DPM++ 2M SDE of diffusers'
    /// <c>sde-dpmsolver++</c>.
    /// </param>
    /// <param name="noise">Optional standard Gaussian noise for the stochastic term; drawn from the scheduler's seed otherwise.</param>
    /// <returns>The sample at the next sigma.</returns>
    /// <remarks>
    /// With h = log(sigma_t / sigma_next) and data predictions D_n, D_{n-1} (h_{n-1} the previous step's h,
    /// r = h_{n-1} / h):
    /// x_next = (sigma_next / sigma_t) e^{-eta h} x + (1 - e^{-(1 + eta) h}) D_n
    ///          + 0.5 (1 - e^{-(1 + eta) h}) (D_n - D_{n-1}) / r + sigma_next sqrt(1 - e^{-2 eta h}) z.
    /// The deterministic part steps exactly to the reduced noise level, so the injected noise restores the variance
    /// of sigma_next instead of adding to it. The final step to sigma = 0 returns the data prediction.
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        if (_sigmas == null)
            throw new InvalidOperationException("Sigmas not initialized. Call SetTimesteps() before Step().");

        int stepIndex = FindTimestepIndex(timestep);
        T sigma = _sigmas[stepIndex];
        T sigmaNext = _sigmas[stepIndex + 1];

        // Data prediction D_n in sigma space.
        Vector<T> denoised = ConvertToPredOriginal(modelOutput, sample, sigma);
        denoised = ClipSampleIfNeeded(denoised);

        var previousDenoised = _previousDenoised;
        double previousH = _previousH;
        _previousDenoised = denoised;

        double sigmaD = NumOps.ToDouble(sigma);
        double sigmaNextD = NumOps.ToDouble(sigmaNext);
        if (sigmaNextD <= 0.0)
        {
            // Last step: sigma_next = 0, the sample is the data prediction (diffusers' final first-order step).
            _previousH = double.NaN;
            return denoised;
        }

        double etaValue = Math.Max(0.0, NumOps.ToDouble(eta));
        double h = Math.Log(sigmaD / sigmaNextD);
        double etaH = etaValue * h;
        _previousH = h;

        // (sigma_next / sigma) e^{-eta h} x + (1 - e^{-(1 + eta) h}) D_n
        double sampleCoefficient = sigmaNextD / sigmaD * Math.Exp(-etaH);
        double dataCoefficient = -ExpM1(-h - etaH);
        var prevSample = Engine.Add(
            Engine.Multiply(sample, NumOps.FromDouble(sampleCoefficient)),
            Engine.Multiply(denoised, NumOps.FromDouble(dataCoefficient)));

        if (previousDenoised != null && !double.IsNaN(previousH) && previousH > 0.0)
        {
            // Second-order midpoint correction 0.5 (1 - e^{-(1 + eta) h}) (D_n - D_{n-1}) / r, r = h_{n-1} / h.
            double r = previousH / h;
            var difference = Engine.Subtract(denoised, previousDenoised);
            prevSample = Engine.Add(prevSample, Engine.Multiply(difference, NumOps.FromDouble(0.5 * dataCoefficient / r)));
        }

        if (etaValue > 0.0)
        {
            double noiseStrength = sigmaNextD * Math.Sqrt(Math.Max(0.0, -ExpM1(-2.0 * etaH)));
            if (noiseStrength > 0.0)
            {
                var sdeNoise = noise ?? GenerateNoise(sample.Length);
                prevSample = Engine.Add(prevSample, Engine.Multiply(sdeNoise, NumOps.FromDouble(noiseStrength)));
            }
        }

        return prevSample;
    }

    /// <summary>e^x - 1, accurate for small |x| (torch.expm1).</summary>
    private static double ExpM1(double x)
        => Math.Abs(x) < 1e-5 ? x + 0.5 * x * x + x * x * x / 6.0 : Math.Exp(x) - 1.0;

    /// <summary>
    /// Generates Gaussian noise with the scheduler's random state.
    /// </summary>
    private Vector<T> GenerateNoise(int length)
    {
        var result = SeededNoiseTensors.StandardNormalVector<T>(length, _random);

        return result;
    }

    private Vector<T> ConvertToPredOriginal(Vector<T> modelOutput, Vector<T> sample, T sigma)
    {
        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                return modelOutput;

            case DiffusionPredictionType.VPrediction:
                // The sample is in sigma space: x0 = sample / (sigma^2 + 1) - v sigma / sqrt(sigma^2 + 1).
                return SchedulerTensorOps.SigmaSpaceVPredictionToSample(modelOutput, sample, sigma);

            default: // Epsilon
                var scaledNoise = Engine.Multiply(modelOutput, sigma);
                return Engine.Subtract(sample, scaledNoise);
        }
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
    /// Creates a DPM++ 2M SDE scheduler with default Stable Diffusion settings.
    /// </summary>
    public static DPMSolverSDEScheduler<T> CreateDefault(int? seed = null)
    {
        return new DPMSolverSDEScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion(), seed);
    }
}
