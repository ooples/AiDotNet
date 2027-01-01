using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Attributes;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Flow matching scheduler implementing rectified flow ODE sampling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Flow matching is a fundamentally different approach from DDPM-style diffusion. Instead of
/// learning to predict noise (epsilon) at each step, the model learns a velocity field v(x_t, t)
/// that defines an ordinary differential equation (ODE) transporting data between noise and signal.
/// </para>
/// <para>
/// <b>For Beginners:</b> Flow matching works like drawing a straight line from noise to image.
///
/// Traditional diffusion (DDPM/DDIM):
/// - Adds noise using: x_t = sqrt(alpha) * image + sqrt(1-alpha) * noise
/// - The path from noise to image is curved (follows a complex schedule)
/// - Needs many steps to follow the curved path accurately
///
/// Flow matching (rectified flow):
/// - Uses simple linear interpolation: x_t = (1-t) * image + t * noise
/// - The path from noise to image is a straight line
/// - Can traverse the straight path in fewer steps (often 20-50 vs 50-100+)
/// - The model predicts velocity v = noise - image (direction to move)
///
/// ODE sampling step:
/// - Start at x_1 (pure noise)
/// - At each step: x_{t-dt} = x_t - dt * v(x_t, t)
/// - After all steps: arrive at x_0 (clean image)
///
/// Used by:
/// - Stable Diffusion 3 (SD3)
/// - FLUX.1
/// - Stable Diffusion 3.5
/// </para>
/// <para>
/// <b>Reference:</b> Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023;
/// Liu et al., "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", ICLR 2023
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed partial class FlowMatchingScheduler<T> : NoiseSchedulerBase<T>, INoiseSchedulerTrainingTarget<T>,
    IImageSequenceLengthAware, IContinuousModelTimesteps
{
    /// <inheritdoc />
    private protected override bool UsesStandardForwardDiffusion => false;

    /// <summary>
    /// Sigma values for each timestep (optional noise scaling for stochastic sampling).
    /// </summary>
    private Vector<T>? _sigmas;

    /// <summary>
    /// The continuous time values corresponding to the discrete timesteps.
    /// </summary>
    /// <remarks>
    /// Maps integer timesteps to continuous t in [0, 1] where t=0 is clean and t=1 is noise.
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _timeValues;

    // The names below are the saved form, which the private constructor reads back.
    /// <summary>
    /// The timestep shift: the noise level t of the linear schedule becomes shift * t / (1 + (shift - 1) * t).
    /// </summary>
    [JsonProperty("shift")]
    private readonly double _shift;

    /// <summary>Whether the shift is resolution-dependent (diffusers' <c>use_dynamic_shifting</c>).</summary>
    [JsonProperty("useDynamicShifting")]
    private readonly bool _useDynamicShifting;

    /// <summary>The <c>mu</c> at <see cref="_baseImageSequenceLength"/> tokens (diffusers' <c>base_shift</c>).</summary>
    [JsonProperty("baseShift")]
    private readonly double _baseShift;

    /// <summary>The <c>mu</c> at <see cref="_maxImageSequenceLength"/> tokens (diffusers' <c>max_shift</c>).</summary>
    [JsonProperty("maxShift")]
    private readonly double _maxShift;

    /// <summary>diffusers' <c>base_image_seq_len</c>.</summary>
    [JsonProperty("baseImageSequenceLength")]
    private readonly int _baseImageSequenceLength;

    /// <summary>diffusers' <c>max_image_seq_len</c>.</summary>
    [JsonProperty("maxImageSequenceLength")]
    private readonly int _maxImageSequenceLength;

    /// <summary>How mu follows from the token count (and step count) with dynamic shifting.</summary>
    [JsonProperty("dynamicShiftRule")]
    private readonly FlowMatchingDynamicShiftRule _dynamicShiftRule;

    /// <summary>The token count of the sample being generated, set by the model before each schedule.</summary>
    private int? _imageSequenceLength;

    /// <summary>
    /// The shifted noise level of each inference step, then 0 for the clean sample; null when the shift is 1,
    /// where the noise levels are the training table's.
    /// </summary>
    private double[]? _scheduleTimes;

    /// <summary>diffusers' <c>shift_terminal</c>, or null.</summary>
    [JsonProperty("shiftTerminal")]
    private readonly double? _shiftTerminal;

    /// <summary>
    /// Which unshifted noise-level grid the schedule starts from; each diffusers pipeline builds its own (internal: the
    /// model that owns the scheduler sets it).
    /// </summary>
    [JsonProperty("sigmaGrid")]
    internal FlowMatchingSigmaGrid SigmaGrid { get; init; } = FlowMatchingSigmaGrid.OneOverSteps;

    /// <summary>
    /// diffusers' <c>invert_sigmas</c> (OmniGen): the denoiser's time runs the other way, from 0 at pure noise to 1 at
    /// the clean sample, so it embeds <c>1 - t</c> and predicts the velocity <c>x_0 - noise</c>. The sampler takes the
    /// same Euler steps (diffusers: sigmas 1 - t, then 1, and <c>x + (sigma_next - sigma) v</c>). Velocity prediction
    /// only; internal: the model that owns the scheduler sets it.
    /// </summary>
    internal bool InvertSigmas { get; init; }

    /// <summary>
    /// Initializes a new flow matching scheduler with rectified flow defaults.
    /// </summary>
    /// <param name="config">
    /// Scheduler configuration. Use <see cref="SchedulerConfig{T}.CreateRectifiedFlow"/> for SD3/FLUX defaults.
    /// The prediction type should be VPrediction for rectified flow models.
    /// </param>
    /// <example>
    /// <code>
    /// // Create for Stable Diffusion 3
    /// var scheduler = new FlowMatchingScheduler&lt;float&gt;(
    ///     SchedulerConfig&lt;float&gt;.CreateRectifiedFlow());
    ///
    /// // Set up 28 inference steps (recommended for SD3)
    /// scheduler.SetTimesteps(28);
    ///
    /// // Denoising loop
    /// var noisySample = new Vector&lt;float&gt;(64);
    /// var eta = 0f; // Deterministic
    /// foreach (var t in scheduler.Timesteps)
    /// {
    ///     // Your noise predictor supplies the velocity for this timestep.
    ///     var velocity = new Vector&lt;float&gt;(64);
    ///     noisySample = scheduler.Step(velocity, t, noisySample, eta);
    /// }
    /// </code>
    /// </example>
    public FlowMatchingScheduler(SchedulerConfig<T> config)
        : this(config, shift: 1.0, useDynamicShifting: false)
    {
    }

    /// <summary>
    /// Reads a saved scheduler. Up to 0.237.0 there was no shift setting, so a file without one describes an unshifted schedule.
    /// </summary>
    [JsonConstructor]
    private FlowMatchingScheduler(SchedulerConfig<T> config, double? shift, bool? useDynamicShifting, double? baseShift,
        double? maxShift, int? baseImageSequenceLength, int? maxImageSequenceLength,
        FlowMatchingDynamicShiftRule? dynamicShiftRule, double? shiftTerminal)
        : this(config, shift ?? 1.0, useDynamicShifting ?? false, baseShift ?? 0.5, maxShift ?? 1.15,
            baseImageSequenceLength ?? 256, maxImageSequenceLength ?? 4096,
            dynamicShiftRule ?? FlowMatchingDynamicShiftRule.Linear, shiftTerminal)
    {
    }

    /// <summary>
    /// Initializes a new flow matching scheduler with timestep shifting, as diffusers' <c>FlowMatchEulerDiscreteScheduler</c>.
    /// </summary>
    /// <param name="config">Scheduler configuration (see <see cref="FlowMatchingScheduler{T}(SchedulerConfig{T})"/>).</param>
    /// <param name="shift">
    /// The fixed timestep shift (<c>shift</c>): each inference noise level t becomes shift * t / (1 + (shift - 1) * t),
    /// which spends more of the steps at high noise. 1 leaves the schedule linear; Stable Diffusion 3 and 3.5 use 3.0,
    /// Lumina-Image 2.0 6.0. Ignored when <paramref name="useDynamicShifting"/> is set.
    /// </param>
    /// <param name="useDynamicShifting">
    /// Whether the shift depends on the resolution (<c>use_dynamic_shifting</c>, FLUX): for a sample of n tokens,
    /// mu = calculate_shift(n, baseImageSequenceLength, maxImageSequenceLength, baseShift, maxShift), the linear
    /// interpolation of <paramref name="baseShift"/> at <paramref name="baseImageSequenceLength"/> tokens and
    /// <paramref name="maxShift"/> at <paramref name="maxImageSequenceLength"/>, and each noise level t becomes
    /// time_shift(mu, 1, t) = e^mu / (e^mu + (1 / t - 1)). The diffusion model sets the token count from the latent
    /// size before every generation.
    /// </param>
    /// <param name="baseShift">The mu at <paramref name="baseImageSequenceLength"/> tokens (<c>base_shift</c>).</param>
    /// <param name="maxShift">The mu at <paramref name="maxImageSequenceLength"/> tokens (<c>max_shift</c>).</param>
    /// <param name="baseImageSequenceLength">The token count of <paramref name="baseShift"/> (<c>base_image_seq_len</c>).</param>
    /// <param name="maxImageSequenceLength">The token count of <paramref name="maxShift"/> (<c>max_image_seq_len</c>).</param>
    /// <param name="dynamicShiftRule">
    /// How mu follows from the sample with dynamic shifting: <see cref="FlowMatchingDynamicShiftRule.Linear"/> is
    /// <c>calculate_shift</c> above (FLUX.1); <see cref="FlowMatchingDynamicShiftRule.Flux2Empirical"/> is diffusers'
    /// <c>compute_empirical_mu(image_seq_len, num_steps)</c> (FLUX.2), which ignores the four interpolation settings.
    /// </param>
    /// <param name="shiftTerminal">
    /// The noise level the last inference step ends on (diffusers' <c>shift_terminal</c>, LTX-Video 0.1): after the
    /// shift, 1 - t is rescaled so the last step's t is exactly this value. Null (the default) leaves the shifted
    /// schedule as it is.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The shift is not a positive finite number, the shifts are not finite, the sequence lengths are not positive
    /// and increasing, or the terminal shift is outside (0, 1).
    /// </exception>
    public FlowMatchingScheduler(
        SchedulerConfig<T> config,
        double shift = 1.0,
        bool useDynamicShifting = false,
        double baseShift = 0.5,
        double maxShift = 1.15,
        int baseImageSequenceLength = 256,
        int maxImageSequenceLength = 4096,
        FlowMatchingDynamicShiftRule dynamicShiftRule = FlowMatchingDynamicShiftRule.Linear,
        double? shiftTerminal = null)
        : base(config)
    {
        if (shiftTerminal is double terminal && (!(terminal > 0) || !(terminal < 1)))
            throw new ArgumentOutOfRangeException(nameof(shiftTerminal), terminal, "The terminal shift must lie in (0, 1).");
        _shiftTerminal = shiftTerminal;
        if (!(shift > 0) || double.IsInfinity(shift))
            throw new ArgumentOutOfRangeException(nameof(shift), shift, "The timestep shift must be a positive finite number.");
        if (double.IsNaN(baseShift) || double.IsInfinity(baseShift))
            throw new ArgumentOutOfRangeException(nameof(baseShift), baseShift, "The base shift must be finite.");
        if (double.IsNaN(maxShift) || double.IsInfinity(maxShift))
            throw new ArgumentOutOfRangeException(nameof(maxShift), maxShift, "The max shift must be finite.");
        if (baseImageSequenceLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(baseImageSequenceLength), baseImageSequenceLength,
                "The base image sequence length must be positive.");
        if (maxImageSequenceLength <= baseImageSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(maxImageSequenceLength), maxImageSequenceLength,
                "The max image sequence length must exceed the base image sequence length.");
        _useDynamicShifting = useDynamicShifting;
        _dynamicShiftRule = dynamicShiftRule;
        _baseShift = baseShift;
        _maxShift = maxShift;
        _baseImageSequenceLength = baseImageSequenceLength;
        _maxImageSequenceLength = maxImageSequenceLength;
        _shift = shift;
        // Pre-compute continuous time values for all training timesteps
        _timeValues = ComputeTimeValues(config.TrainTimesteps);
    }

    /// <summary>
    /// Creates a flow matching scheduler with default SD3/FLUX configuration.
    /// </summary>
    /// <returns>A new flow matching scheduler ready for use.</returns>
    public static FlowMatchingScheduler<T> CreateDefault()
    {
        return new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow());
    }

    /// <summary>
    /// Sets up linearly-spaced inference timesteps for flow matching.
    /// </summary>
    /// <param name="inferenceSteps">Number of denoising steps. 20-50 recommended for quality, 4-8 for speed.</param>
    /// <remarks>
    /// <para>
    /// Flow matching uses linearly spaced timesteps from T-1 down to 0, with optional
    /// time shifting for improved sampling quality.
    /// </para>
    /// </remarks>
    public override void SetTimesteps(int inferenceSteps)
    {
        if (inferenceSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(inferenceSteps), "Inference steps must be positive.");
        if (inferenceSteps > Config.TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(inferenceSteps),
                $"Inference steps ({inferenceSteps}) cannot exceed training timesteps ({Config.TrainTimesteps}).");

        // Linearly spaced timesteps from T-1 to 0
        var timestepList = new List<int>();
        double stepSize = (double)(Config.TrainTimesteps - 1) / inferenceSteps;

        for (int i = 0; i < inferenceSteps; i++)
        {
            int timestep = (int)Math.Round((Config.TrainTimesteps - 1) - i * stepSize);
            // Keep the schedule strictly decreasing: when inferenceSteps == TrainTimesteps the step
            // size drops below 1 and rounding would repeat a timestep (a zero-length Euler step).
            if (timestepList.Count > 0)
                timestep = Math.Min(timestep, timestepList[timestepList.Count - 1] - 1);
            timestep = Math.Max(0, Math.Min(timestep, Config.TrainTimesteps - 1));
            timestepList.Add(timestep);
        }

        var (shiftValue, linearTimeShift) = EffectiveShift(inferenceSteps);
        bool exactSchedule = shiftValue != 1.0 || linearTimeShift || _shiftTerminal is not null
            || SigmaGrid != FlowMatchingSigmaGrid.OneOverSteps || InvertSigmas;
        _scheduleTimes = exactSchedule ? ShiftSchedule(timestepList, shiftValue, linearTimeShift) : null;

        // Install this linearly spaced schedule. The base SetTimesteps uses an integer stride
        // (TrainTimesteps / inferenceSteps), which for non-divisor step counts stops well short of
        // t = 0 (e.g. 600 of 1000 steps covered only timesteps 999..400) and would discard this list.
        SetTimestepArray(timestepList.ToArray());

        // Compute sigmas for optional stochastic sampling
        _sigmas = ComputeSigmas(inferenceSteps);
    }

    /// <summary>
    /// Performs one flow matching ODE step (Euler method).
    /// </summary>
    /// <param name="modelOutput">The model's velocity prediction v(x_t, t).</param>
    /// <param name="timestep">The current timestep.</param>
    /// <param name="sample">The current sample x_t.</param>
    /// <param name="eta">Stochasticity parameter (0 = deterministic ODE, >0 = stochastic SDE).</param>
    /// <param name="noise">Optional noise for stochastic sampling.</param>
    /// <returns>The denoised sample at the previous timestep.</returns>
    /// <remarks>
    /// <para>
    /// The Euler ODE step for rectified flow:
    ///   x_{t-dt} = x_t - dt * v(x_t, t)
    ///
    /// where dt is the step size in continuous time and v is the predicted velocity.
    ///
    /// For v-prediction (rectified flow), the velocity v = noise - x_0, so:
    ///   x_0 = x_t - t * v  (predicted clean sample)
    ///   x_{t-dt} = (1 - (t-dt)) * x_0 + (t-dt) * noise
    ///
    /// This simplifies to the Euler step: x_{t-dt} = x_t - dt * v
    /// </para>
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);
        ThrowIfInvertedWithoutVelocity();

        // Get continuous time t for current and previous timestep
        T currentT, prevT;
        int scheduleIndex = _scheduleTimes is null ? -1 : IndexInSchedule(timestep);
        if (_scheduleTimes is not null && scheduleIndex >= 0)
        {
            currentT = NumOps.FromDouble(_scheduleTimes[scheduleIndex]);
            prevT = NumOps.FromDouble(_scheduleTimes[scheduleIndex + 1]);
        }
        else
        {
            currentT = GetContinuousTime(timestep);
            prevT = GetPreviousContinuousTime(timestep);
        }

        // dt = t_prev - t_current (negative because we go from t=1 to t=0)
        T dt = NumOps.Subtract(prevT, currentT);

        var etaDouble = NumOps.ToDouble(eta);
        bool addNoise = etaDouble > 0 && noise != null;
        T noiseScale = addNoise
            ? NumOps.Multiply(eta, NumOps.FromDouble(Math.Abs(NumOps.ToDouble(dt))))
            : NumOps.Zero;

        if (Config.PredictionType == DiffusionPredictionType.VPrediction)
        {
            T cModel = InvertSigmas ? NumOps.Negate(dt) : dt;
            return addNoise
                ? SchedulerTensorOps.LinearCombine3(sample, NumOps.One, modelOutput, cModel, noise!, noiseScale)
                : SchedulerTensorOps.LinearCombine2(sample, NumOps.One, modelOutput, cModel);
        }

        if (!Config.ClipSample && SchedulerTensorOps.CanUseFusedLinearCombine<T>())
        {
            if (Config.PredictionType == DiffusionPredictionType.Epsilon)
            {
                T oneMinusT = NumOps.Subtract(NumOps.One, currentT);
                T oneMinusTprev = NumOps.Subtract(NumOps.One, prevT);
                T scale = NumOps.GreaterThan(oneMinusT, NumOps.Zero)
                    ? NumOps.Divide(oneMinusTprev, oneMinusT)
                    : oneMinusTprev;
                T cModel = NumOps.Subtract(prevT, NumOps.Multiply(scale, currentT));
                return addNoise
                    ? SchedulerTensorOps.LinearCombine3(sample, scale, modelOutput, cModel, noise!, noiseScale)
                    : SchedulerTensorOps.LinearCombine2(sample, scale, modelOutput, cModel);
            }
            else if (NumOps.GreaterThan(currentT, NumOps.FromDouble(1e-6)))
            {
                T cSample = NumOps.Divide(prevT, currentT);
                T cModel = NumOps.Subtract(NumOps.One, cSample);
                return addNoise
                    ? SchedulerTensorOps.LinearCombine3(sample, cSample, modelOutput, cModel, noise!, noiseScale)
                    : SchedulerTensorOps.LinearCombine2(sample, cSample, modelOutput, cModel);
            }
        }

        Vector<T> prevSample;

        if (Config.PredictionType == DiffusionPredictionType.Epsilon)
        {
            // If predicting noise, invert x_t = (1 - t) * x_0 + t * noise: x_0 = (x_t - t * noise) / (1 - t).
            // At t = 1 the sample is pure noise and carries no x_0 information, so x_t - t * noise is kept.
            var tScaled = Engine.Multiply(modelOutput, currentT);
            var predictedOriginal = Engine.Subtract(sample, tScaled);
            var oneMinusT = NumOps.Subtract(NumOps.One, currentT);
            if (NumOps.GreaterThan(oneMinusT, NumOps.Zero))
                predictedOriginal = Engine.Divide(predictedOriginal, oneMinusT);
            predictedOriginal = ClipSampleIfNeeded(predictedOriginal);

            // Compute velocity from predicted original: v = (noise - x_0) ≈ (x_t - x_0) / t
            // Euler step: x_prev = (1 - t_prev) * x_0 + t_prev * noise
            var oneMinusTprev = NumOps.Subtract(NumOps.One, prevT);
            prevSample = SchedulerTensorOps.LinearCombine2(predictedOriginal, oneMinusTprev, modelOutput, prevT);
        }
        else // DiffusionPredictionType.Sample
        {
            // Model directly predicts x_0
            var predictedOriginal = ClipSampleIfNeeded(modelOutput);

            // Compute noise from x_t and x_0: noise = (x_t - (1-t)*x_0) / t
            // Then: x_prev = (1 - t_prev) * x_0 + t_prev * noise
            if (NumOps.GreaterThan(currentT, NumOps.FromDouble(1e-6)))
            {
                var oneMinusT = NumOps.Subtract(NumOps.One, currentT);
                var signalComponent = Engine.Multiply(predictedOriginal, oneMinusT);
                var noiseComponent = Engine.Subtract(sample, signalComponent);
                var estimatedNoise = Engine.Divide(noiseComponent, currentT);

                var oneMinusTprev = NumOps.Subtract(NumOps.One, prevT);
                prevSample = SchedulerTensorOps.LinearCombine2(predictedOriginal, oneMinusTprev, estimatedNoise, prevT);
            }
            else
            {
                // At t≈0, we're already at the clean sample
                prevSample = predictedOriginal;
            }
        }

        // Optional stochastic noise injection
        if (addNoise)
        {
            prevSample = SchedulerTensorOps.LinearCombine2(prevSample, NumOps.One, noise!, noiseScale);
        }

        return prevSample;
    }

    /// <summary>
    /// Adds noise using flow matching linear interpolation.
    /// </summary>
    /// <param name="originalSample">The clean sample x_0.</param>
    /// <param name="noise">The target noise.</param>
    /// <param name="timestep">The timestep determining noise level.</param>
    /// <returns>The noisy sample x_t = (1-t)*x_0 + t*noise.</returns>
    /// <remarks>
    /// <para>
    /// Flow matching uses simple linear interpolation between the clean sample and noise,
    /// unlike DDPM which uses sqrt-based scaling. This creates a straight interpolation path.
    /// </para>
    /// </remarks>
    public override Vector<T> AddNoise(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        if (originalSample == null)
            throw new ArgumentNullException(nameof(originalSample));
        if (noise == null)
            throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));
        if (timestep < 0 || timestep >= Config.TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep));

        // Flow matching: x_t = (1 - t) * x_0 + t * noise
        T t = GetContinuousTime(timestep);
        T oneMinusT = NumOps.Subtract(NumOps.One, t);

        return SchedulerTensorOps.LinearCombine2(originalSample, oneMinusT, noise, t);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The target matches how <see cref="Step"/> reads the model output for x_t = (1 - t) x_0 + t noise: the velocity
    /// noise - x_0 for v-prediction (rectified flow), the noise for epsilon prediction and x_0 for sample prediction.
    /// </remarks>
    /// <summary>
    /// Forward-noises to the exact (shifted) schedule time the sampler steps from at <paramref name="timestep"/>,
    /// so an image-to-X start lies on the trajectory <see cref="Step"/> integrates (diffusers' <c>scale_noise</c>
    /// at the step index); <see cref="AddNoise"/> stays on the training table.
    /// </summary>
    internal override Vector<T> AddNoiseOnSchedule(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        int index = _scheduleTimes is null ? -1 : IndexInSchedule(timestep);
        if (index < 0)
            return AddNoise(originalSample, noise, timestep);

        if (originalSample == null)
            throw new ArgumentNullException(nameof(originalSample));
        if (noise == null)
            throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));

        T t = NumOps.FromDouble(_scheduleTimes![index]);
        return SchedulerTensorOps.LinearCombine2(originalSample, NumOps.Subtract(NumOps.One, t), noise, t);
    }

    public Vector<T> GetTrainingTarget(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        if (originalSample == null)
            throw new ArgumentNullException(nameof(originalSample));
        if (noise == null)
            throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));

        ThrowIfInvertedWithoutVelocity();
        return Config.PredictionType switch
        {
            DiffusionPredictionType.VPrediction => InvertSigmas
                ? Engine.Subtract(originalSample, noise)
                : Engine.Subtract(noise, originalSample),
            DiffusionPredictionType.Sample => originalSample,
            _ => noise,
        };
    }

    /// <inheritdoc />
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["scheduler_type"] = "FlowMatching";
        state["shift"] = _shift;
        state["use_dynamic_shifting"] = _useDynamicShifting;
        state["base_shift"] = _baseShift;
        state["max_shift"] = _maxShift;
        state["base_image_seq_len"] = _baseImageSequenceLength;
        state["max_image_seq_len"] = _maxImageSequenceLength;
        state["dynamic_shift_rule"] = _dynamicShiftRule.ToString();
        if (_shiftTerminal is double terminal) state["shift_terminal"] = terminal;
        if (_scheduleTimes is not null) state["schedule_times"] = (double[])_scheduleTimes.Clone();
        return state;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The exact (shifted) schedule times are restored with the timestep IDs they belong to, and the sigmas are
    /// rebuilt from them. A state without <c>schedule_times</c> (an unshifted schedule, or one saved before they
    /// were checkpointed) samples on the training table at the restored IDs.
    /// </remarks>
    /// <exception cref="ArgumentException">The schedule times are not a double array of finite values in [0, 1]
    /// one longer than the restored timesteps.</exception>
    public override void LoadState(Dictionary<string, object> state)
    {
        if (state is null)
            throw new ArgumentNullException(nameof(state));
        if (!state.TryGetValue("timesteps", out var timestepsObj) || timestepsObj is not int[] timesteps)
        {
            base.LoadState(state);
            return;
        }

        double[]? times = null;
        if (state.TryGetValue("schedule_times", out var timesObj))
        {
            if (timesObj is not double[] saved)
                throw new ArgumentException("The checkpointed schedule_times must be a double array.", nameof(state));
            if (saved.Length != timesteps.Length + 1)
                throw new ArgumentException(
                    $"The checkpoint has {saved.Length} schedule times for {timesteps.Length} timesteps; expected "
                    + $"{timesteps.Length + 1}.", nameof(state));
            foreach (double value in saved)
            {
                if (!(value >= 0.0 && value <= 1.0))
                    throw new ArgumentException(
                        $"The checkpointed schedule time {value:R} is not a finite value in [0, 1].", nameof(state));
            }
            times = (double[])saved.Clone();
        }

        base.LoadState(state);
        _scheduleTimes = times;
        _sigmas = ComputeSigmas(Timesteps.Length);
    }

    /// <summary>
    /// Shifts the linear schedule (diffusers' <c>sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)</c>): replaces
    /// each timestep in <paramref name="timesteps"/> by the training timestep nearest its shifted noise level, kept
    /// strictly decreasing, and returns the exact shifted noise levels followed by 0.
    /// </summary>
    private double[] ShiftSchedule(List<int> timesteps, double shift, bool linearTimeShift)
    {
        int last = Config.TrainTimesteps - 1;
        int n = timesteps.Count;
        var times = new double[n + 1];
        // 1 - shifted t, formed from the unshifted t: subtracting an already-shifted t from 1 cancels to 0 once a
        // large shift (e.g. dynamic mu ~ 178 at LTX-Video's default token count) rounds every shifted t to 1.
        var complements = new double[n];
        for (int i = 0; i < n; i++)
        {
            double t = BaseGridTime(i, n, shift);
            // Fixed shift and exponential time shift (shift = e^mu): shift t / (1 + (shift - 1) t), complement
            // (1 - t) / (1 + (shift - 1) t). Linear time shift (diffusers' _time_shift_linear, shift = mu):
            // mu / (mu + 1 / t - 1) = mu t / (mu t + 1 - t), complement (1 - t) / (mu t + 1 - t).
            times[i] = linearTimeShift
                ? shift / (shift + (1.0 / t) - 1.0)
                : shift * t / (1.0 + (shift - 1.0) * t);
            complements[i] = linearTimeShift
                ? (1.0 - t) / ((shift * t) + 1.0 - t)
                : (1.0 - t) / (1.0 + ((shift - 1.0) * t));
        }

        if (_shiftTerminal is double terminal && n > 1)
        {
            // diffusers' stretch_shift_to_terminal: 1 - t scaled so the last step lands on shift_terminal. A single
            // step (n == 1) has only t = 1 and stays the pure-noise-to-clean update (stretching it is 0 / 0).
            double lastComplement = complements[n - 1];
            if (!(lastComplement > 0))
                throw new InvalidOperationException(
                    $"The timestep shift {shift:R} is too large to stretch the schedule to the terminal shift {terminal:R}.");
            for (int i = 0; i < n; i++)
                times[i] = 1.0 - (complements[i] / lastComplement * (1.0 - terminal));
        }

        for (int i = 0; i < n; i++)
        {
            if (double.IsNaN(times[i]) || double.IsInfinity(times[i]))
                throw new InvalidOperationException(
                    $"The timestep shift {shift:R} produces a non-finite noise level at step {i} of {n}.");
        }

        for (int i = 0; i < n; i++)
        {
            int timestep = (int)Math.Round(times[i] * last);
            if (i > 0) timestep = Math.Min(timestep, timesteps[i - 1] - 1);
            // Leave room for the remaining entries: a shift below 1 crowds the tail toward t = 0, and rounded IDs
            // that collapse onto 0 would make the first-match lookup in Step repeat an interval and skip the
            // terminal one. n <= TrainTimesteps, so n - 1 - i never exceeds the previous ID minus one.
            timestep = Math.Max(timestep, n - 1 - i);
            timesteps[i] = Math.Max(0, Math.Min(timestep, last));
        }
        return times;
    }

    /// <summary>The unshifted noise level of inference step <paramref name="i"/> of <paramref name="n"/>.</summary>
    private double BaseGridTime(int i, int n, double shift)
    {
        int trainSteps = Config.TrainTimesteps;
        switch (SigmaGrid)
        {
            case FlowMatchingSigmaGrid.OneToOneOverTrainSteps:
                // CogView4: linspace(T, 1, N) / T.
                return n == 1 ? 1.0 : 1.0 - (i * (1.0 - (1.0 / trainSteps)) / (n - 1));
            case FlowMatchingSigmaGrid.SchedulerDefault:
            {
                // diffusers' set_timesteps without sigmas: linspace(1, sigma_min, N), sigma_min the shifted training
                // sigma of 1 / T, and the grid is then shifted (again).
                double minimum = shift * (1.0 / trainSteps) / (1.0 + (shift - 1.0) * (1.0 / trainSteps));
                return n == 1 ? 1.0 : 1.0 - (i * (1.0 - minimum) / (n - 1));
            }
            default:
                // FLUX, HunyuanVideo, LTX-Video pipelines: linspace(1, 1 / N, N).
                return 1.0 - ((double)i / n);
        }
    }

    /// <inheritdoc />
    void IImageSequenceLengthAware.SetImageSequenceLength(int imageSequenceLength)
    {
        if (imageSequenceLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(imageSequenceLength), imageSequenceLength,
                "The image sequence length must be positive.");
        _imageSequenceLength = imageSequenceLength;
    }

    /// <summary>
    /// The shift of this schedule: the fixed shift, or with dynamic shifting e^mu for the current token count
    /// (time_shift(mu, 1, t) is the fixed-shift map with shift = e^mu).
    /// </summary>
    private (double Shift, bool LinearTimeShift) EffectiveShift(int inferenceSteps)
    {
        if (!_useDynamicShifting) return (_shift, false);
        if (_imageSequenceLength is not int sequenceLength)
            throw new InvalidOperationException(
                "This scheduler shifts its timesteps by resolution (useDynamicShifting) and needs the token count of the "
                + "sample first; generate through the diffusion model, which sets it from the latent size.");
        switch (_dynamicShiftRule)
        {
            case FlowMatchingDynamicShiftRule.Flux2Empirical:
                return (Math.Exp(EmpiricalMu(sequenceLength, inferenceSteps)), false);
            case FlowMatchingDynamicShiftRule.SquareRootLinearTimeShift:
                // CogView4's calculate_shift: mu = sqrt(n / base_seq_len) * max_shift + base_shift, used linearly.
                return (Math.Sqrt((double)sequenceLength / _baseImageSequenceLength) * _maxShift + _baseShift, true);
            default:
            {
                // diffusers' calculate_shift: mu = n * m + b, the line through (base_seq_len, base_shift) and (max_seq_len, max_shift).
                double slope = (_maxShift - _baseShift) / (_maxImageSequenceLength - _baseImageSequenceLength);
                double mu = sequenceLength * slope + (_baseShift - slope * _baseImageSequenceLength);
                return (Math.Exp(mu), false);
            }
        }
    }

    /// <summary>
    /// diffusers' FLUX.2 <c>compute_empirical_mu(image_seq_len, num_steps)</c>.
    /// </summary>
    internal static double EmpiricalMu(int imageSequenceLength, int numSteps)
    {
        const double a1 = 8.73809524e-05, b1 = 1.89833333;
        const double a2 = 0.00016927, b2 = 0.45666666;
        if (imageSequenceLength > 4300)
            return a2 * imageSequenceLength + b2;
        double m200 = a2 * imageSequenceLength + b2;
        double m10 = a1 * imageSequenceLength + b1;
        double a = (m200 - m10) / 190.0;
        double b = m200 - 200.0 * a;
        return a * numSteps + b;
    }

    /// <inheritdoc />
    /// <remarks>
    /// With <see cref="InvertSigmas"/>, <c>1 - t</c> for the noise level t the sampler uses at
    /// <paramref name="timestep"/> (OmniGen's scheduler_config has num_train_timesteps 1, so diffusers' timesteps are
    /// the inverted sigmas themselves); otherwise the integer timestep.
    /// </remarks>
    double IContinuousModelTimesteps.ModelTimestep(int timestep)
    {
        if (!InvertSigmas) return timestep;
        int index = _scheduleTimes is null ? -1 : IndexInSchedule(timestep);
        double t = index >= 0 ? _scheduleTimes![index] : NumOps.ToDouble(GetContinuousTime(timestep));
        return 1.0 - t;
    }

    /// <inheritdoc />
    bool IContinuousModelTimesteps.HasContinuousModelTimesteps => InvertSigmas;

    double IContinuousModelTimesteps.TrainingModelTimestep(int timestep)
        => InvertSigmas ? 1.0 - NumOps.ToDouble(GetContinuousTime(timestep)) : timestep;

    private void ThrowIfInvertedWithoutVelocity()
    {
        if (InvertSigmas && Config.PredictionType != DiffusionPredictionType.VPrediction)
            throw new NotSupportedException("Inverted sigmas are defined for velocity prediction only.");
    }

    /// <summary>
    /// The position of <paramref name="timestep"/> in the inference schedule, or -1.
    /// </summary>
    private int IndexInSchedule(int timestep)
    {
        var timesteps = Timesteps;
        for (int i = 0; i < timesteps.Length; i++)
            if (timesteps[i] == timestep) return i;
        return -1;
    }

    /// <summary>
    /// Converts an integer timestep to continuous time t in [0, 1].
    /// </summary>
    /// <param name="timestep">Integer timestep in [0, TrainTimesteps-1].</param>
    /// <returns>Continuous time t where 0 = clean sample and 1 = pure noise.</returns>
    private T GetContinuousTime(int timestep)
    {
        if (timestep < 0) return NumOps.Zero;
        if (timestep >= _timeValues.Length) return NumOps.One;
        return _timeValues[timestep];
    }

    /// <summary>
    /// Gets the continuous time for the previous timestep in the inference schedule.
    /// </summary>
    /// <param name="currentTimestep">The current integer timestep.</param>
    /// <returns>The continuous time for the next step closer to t=0.</returns>
    private T GetPreviousContinuousTime(int currentTimestep)
    {
        var timesteps = Timesteps;

        // Find the current timestep in the schedule
        int idx = IndexInSchedule(currentTimestep);

        // If this is the last timestep or not found, return t=0
        if (idx < 0 || idx >= timesteps.Length - 1)
            return NumOps.Zero;

        // Return the time for the next timestep in the schedule
        return GetContinuousTime(timesteps[idx + 1]);
    }

    /// <summary>
    /// Pre-computes continuous time values for all training timesteps.
    /// </summary>
    /// <param name="trainTimesteps">Total number of training timesteps.</param>
    /// <returns>Vector of continuous time values t = timestep / (trainTimesteps - 1).</returns>
    internal static Vector<T> ComputeTimeValues(int trainTimesteps)
    {
        // Formed in double and rounded to T once (t_i = i / (N - 1), as master and diffusers' float64 sigma tables):
        // an index ramp in T stops being exact past 2048 in Half, and multiplying by a scale already rounded to T
        // would round every entry twice.
        var engine = AiDotNetEngine.Current;
        double scale = 1.0 / (trainTimesteps - 1);
        var indices = engine.TensorArange<double>(0.0, trainTimesteps, 1.0);
        return engine.TensorMultiplyScalar(indices, scale).Cast<T>().ToVector();
    }

    /// <summary>
    /// Computes sigma values for optional stochastic sampling.
    /// </summary>
    /// <param name="inferenceSteps">Number of inference steps.</param>
    /// <returns>Sigma values derived from the continuous time schedule.</returns>
    private Vector<T> ComputeSigmas(int inferenceSteps)
    {
        if (_scheduleTimes is not null)
            return new Tensor<double>(new[] { _scheduleTimes.Length }, new Vector<double>(_scheduleTimes))
                .Cast<T>().ToVector();

        var timesteps = Timesteps;
        int count = Math.Min(timesteps.Length, inferenceSteps);
        var scheduled = new int[count];
        Array.Copy(timesteps, scheduled, count);

        // Sigma is proportional to t (noise level) in flow matching; the trailing entries (final sigma = 0 for
        // the clean sample) stay zero.
        var sigmas = SchedulerTensorOps.Gather(_timeValues, scheduled);
        return Vector<T>.Concatenate(sigmas, new Vector<T>(inferenceSteps + 1 - count));
    }
}

/// <summary>
/// A scheduler whose timesteps depend on the token count of the sample (resolution-dependent shifting); the diffusion
/// model sets it before each schedule.
/// </summary>
internal interface IImageSequenceLengthAware
{
    /// <summary>Sets the token count of the sample the next schedule is for.</summary>
    /// <param name="imageSequenceLength">The number of latent tokens.</param>
    void SetImageSequenceLength(int imageSequenceLength);
}

/// <summary>The unshifted noise-level grid a flow-matching schedule starts from (each diffusers pipeline builds one).</summary>
internal enum FlowMatchingSigmaGrid
{
    /// <summary>linspace(1, 1 / N, N): the FLUX, HunyuanVideo and LTX-Video pipelines.</summary>
    OneOverSteps,

    /// <summary>linspace(T, 1, N) / T: the CogView4 pipeline.</summary>
    OneToOneOverTrainSteps,

    /// <summary>FlowMatchEulerDiscreteScheduler.set_timesteps without sigmas (AuraFlow).</summary>
    SchedulerDefault,
}
