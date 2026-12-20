using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Base class for diffusion model noise schedulers providing common functionality.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class implements the common behavior for all noise schedulers,
/// including beta schedule computation, alpha cumulative product calculation, noise addition,
/// and state management for checkpointing.
/// </para>
/// <para>
/// <b>Note:</b> This class was renamed from StepSchedulerBase to NoiseSchedulerBase to avoid
/// confusion with learning rate schedulers. Noise schedulers are specific to diffusion models.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation that all noise schedulers build upon.
/// It handles the common math and state management that every scheduler needs:
/// - Computing the noise schedule (how much noise at each step)
/// - Tracking the current state for saving/loading
/// - Adding noise during training
///
/// Specific schedulers like DDIM, PNDM, and DPM-Solver extend this base to implement
/// their unique denoising strategies.
/// </para>
/// </remarks>
public abstract class NoiseSchedulerBase<T> : INoiseScheduler<T>
{
    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is a helper that knows how to do math with your
    /// specific number type, whether that's float, double, or decimal.
    /// </para>
    /// </remarks>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the compute engine for GPU-accelerated vectorized operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Gets the configuration options for the scheduler.
    /// </summary>
    /// <inheritdoc />
    public SchedulerConfig<T> Config { get; }

    /// <summary>
    /// Beta values (noise variance) at each training timestep.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Beta represents how much noise is added at each step. Higher beta = more noise.
    /// These values typically increase from a small start value to a larger end value.
    /// </para>
    /// </remarks>
    protected Vector<T> Betas;

    /// <summary>
    /// Alpha values (1 - beta) representing signal retention at each timestep.
    /// </summary>
    protected Vector<T> Alphas;

    /// <summary>
    /// Cumulative product of alphas representing total signal retention at each timestep.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the key value for diffusion: alpha_cumprod[t] tells you what fraction
    /// of the original signal remains at timestep t. At t=0 it's ~1, at t=T it's ~0.
    /// </para>
    /// </remarks>
    protected Vector<T> AlphasCumulativeProduct;

    /// <summary>
    /// The timesteps for the current inference schedule.
    /// </summary>
    private int[] _timesteps = Array.Empty<int>();

    /// <inheritdoc />
    public int[] Timesteps => _timesteps;

    /// <summary>
    /// Sets the timestep array directly. Used by derived schedulers that compute
    /// custom timestep schedules (e.g., LCM, DPM-Solver).
    /// </summary>
    /// <param name="timesteps">The timestep array to use.</param>
    protected void SetTimestepArray(int[] timesteps)
    {
        _timesteps = timesteps ?? Array.Empty<int>();
    }

    /// <inheritdoc />
    public int TrainTimesteps => Config.TrainTimesteps;

    /// <summary>
    /// Whether a diffusion model built this scheduler itself (its constructor default, or one a checkpoint load
    /// restored) rather than receiving it from the caller.
    /// </summary>
    /// <remarks>
    /// A checkpoint load may replace a scheduler the model chose, but never one the caller supplied: that mismatch is
    /// an error. Models pass their default as <c>scheduler ?? new ...</c>, so the constructor argument alone cannot tell
    /// the two apart; where the scheduler was constructed can. It belongs to a model when the first frame above the
    /// scheduler's own constructors that is not library or runtime plumbing is a diffusion model's.
    /// </remarks>
    internal bool CreatedByDiffusionModel { get; } = IsBeingCreatedByDiffusionModel();

    private static bool IsBeingCreatedByDiffusionModel()
    {
        System.Diagnostics.StackFrame[] frames;
        try
        {
            frames = new System.Diagnostics.StackTrace(1, false).GetFrames() ?? Array.Empty<System.Diagnostics.StackFrame>();
        }
        catch (NotSupportedException)
        {
            return false;
        }

        var library = typeof(NoiseSchedulerBase<T>).Assembly;
        foreach (var frame in frames)
        {
            var type = frame.GetMethod()?.DeclaringType;
            if (type is null || IsWithin(type, typeof(NoiseSchedulerBase<>))) continue;
            if (IsWithin(type, typeof(DiffusionModelBase<>))) return true;

            var assembly = type.Assembly;
            bool plumbing = assembly == library || assembly == typeof(object).Assembly
                || (assembly.GetName().Name ?? string.Empty).StartsWith("System.", StringComparison.Ordinal);
            if (!plumbing) return false;
        }

        return false;
    }

    /// <summary>Whether <paramref name="type"/>, or a type it is nested in, derives from the generic base.</summary>
    private static bool IsWithin(Type type, Type genericBase)
    {
        for (Type? declaring = type; declaring is not null; declaring = declaring.DeclaringType)
        {
            for (Type? current = declaring; current is not null; current = current.BaseType)
            {
                if (current.IsGenericType && current.GetGenericTypeDefinition() == genericBase) return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Initializes a new instance of the NoiseSchedulerBase class.
    /// </summary>
    /// <param name="config">Configuration for the scheduler including beta schedule parameters.</param>
    /// <exception cref="ArgumentNullException">Thrown when config is null.</exception>
    /// <exception cref="NotSupportedException">Thrown when an unsupported beta schedule is specified.</exception>
    protected NoiseSchedulerBase(SchedulerConfig<T> config)
    {
        Guard.NotNull(config);
        Config = config;

        int steps = config.TrainTimesteps;
        Betas = new Vector<T>(steps);
        Alphas = new Vector<T>(steps);
        AlphasCumulativeProduct = new Vector<T>(steps);

        InitializeBetaSchedule();
        ComputeAlphas();
        ApplyNoiseScheduleModifiers();
    }

    /// <summary>
    /// Whether this scheduler keeps an exact zero terminal alpha_cumprod under
    /// <see cref="SchedulerConfig{T}.RescaleBetasZeroSnr"/> (DDIM, DDPM). Sigma-space schedulers return false and,
    /// as diffusers does, set the last alpha_cumprod to 2^-24 so sigma_max stays finite.
    /// </summary>
    private protected virtual bool KeepsZeroTerminalSnr => false;

    /// <summary>
    /// Whether the linspace / leading grids span N + 1 points and drop the last (diffusers' DPM-Solver, UniPC and DEIS
    /// <c>set_timesteps</c>) instead of N points (DDIM, DDPM, Euler).
    /// </summary>
    private protected virtual bool SpacesOverExtraStep => false;

    /// <summary>
    /// Whether linspace timesteps stay fractional and noise levels are interpolated between training steps
    /// (diffusers' Euler-family schedulers), instead of rounding them.
    /// </summary>
    private protected virtual bool InterpolatesFractionalTimesteps => false;

    /// <summary>
    /// The SNR shift (CogVideoX's <c>snr_shift_scale</c>) and then the zero-terminal-SNR rescale (Lin et al. 2024,
    /// Algorithm 1) on alpha_cumprod; alphas and betas are re-derived so every table stays consistent.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("one pass over the T training-step schedule in double precision at construction, as diffusers computes it")]
    private void ApplyNoiseScheduleModifiers()
    {
        double scale = Config.SnrShiftScale;
        bool rescale = Config.RescaleBetasZeroSnr;
        if (scale == 1.0 && !rescale) return;

        int steps = Config.TrainTimesteps;
        var abar = new double[steps];
        for (int i = 0; i < steps; i++)
        {
            double a = NumOps.ToDouble(AlphasCumulativeProduct[i]);
            abar[i] = scale == 1.0 ? a : a / (scale + (1.0 - scale) * a);
        }

        if (rescale)
        {
            double first = Math.Sqrt(abar[0]);
            double last = Math.Sqrt(abar[steps - 1]);
            double factor = first / (first - last);
            for (int i = 0; i < steps; i++)
            {
                double root = (Math.Sqrt(abar[i]) - last) * factor;
                abar[i] = root * root;
            }
            abar[steps - 1] = 0.0;
        }

        // DDIM and DDPM keep alpha_cumprod = 0 at the last training step, where an epsilon prediction carries no
        // information about x_0 (x_0 = (x - sqrt(1 - a) eps) / sqrt(a) divides by zero on the first trailing step).
        if (rescale && KeepsZeroTerminalSnr && Config.PredictionType == DiffusionPredictionType.Epsilon)
            throw new ArgumentException(
                "Zero terminal SNR (RescaleBetasZeroSnr) leaves alpha_cumprod = 0 at the last timestep, where an "
                + "epsilon prediction cannot recover the clean sample; use VPrediction or Sample prediction.",
                nameof(Config));

        for (int i = 0; i < steps; i++)
        {
            double alpha = i == 0 ? abar[0] : abar[i] / abar[i - 1];
            AlphasCumulativeProduct[i] = NumOps.FromDouble(abar[i]);
            Alphas[i] = NumOps.FromDouble(alpha);
            Betas[i] = NumOps.FromDouble(1.0 - alpha);
        }

        if (rescale && !KeepsZeroTerminalSnr)
            AlphasCumulativeProduct[steps - 1] = NumOps.FromDouble(Math.Pow(2, -24));
    }

    /// <summary>
    /// Initializes the beta schedule based on the configuration.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The beta schedule determines how noise variance changes across timesteps.
    /// Linear schedules work well for many applications.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This sets up "how much noise to add at each step."
    /// Linear means the noise amount increases steadily from start to end.
    /// </para>
    /// </remarks>
    /// <exception cref="NotSupportedException">Thrown when an unsupported beta schedule type is specified.</exception>
    private void InitializeBetaSchedule()
    {
        int steps = Config.TrainTimesteps;

        switch (Config.BetaSchedule)
        {
            case BetaSchedule.Linear:
                InitializeLinearBetaSchedule(steps);
                break;
            case BetaSchedule.ScaledLinear:
                InitializeScaledLinearBetaSchedule(steps);
                break;
            case BetaSchedule.SquaredCosine:
                InitializeSquaredCosineBetaSchedule(steps);
                break;
            default:
                throw new NotSupportedException($"Beta schedule '{Config.BetaSchedule}' is not supported.");
        }
    }

    /// <summary>
    /// Initializes a linear beta schedule.
    /// </summary>
    /// <param name="steps">Number of timesteps.</param>
    /// <remarks>
    /// Linear interpolation: beta[i] = betaStart + (betaEnd - betaStart) * i / (steps - 1)
    /// </remarks>
    private void InitializeLinearBetaSchedule(int steps)
    {
        var delta = NumOps.Subtract(Config.BetaEnd, Config.BetaStart);
        LinearRamp(steps, Config.BetaStart, delta, Betas.AsWritableSpan().Slice(0, steps));
    }

    /// <summary>
    /// <c>destination[i] = start + delta · (i / (steps − 1))</c> in T, with the same roundings as the per-step
    /// formula: one division, one multiply and one add per element.
    /// </summary>
    private static void LinearRamp(int steps, T start, T delta, Span<T> destination)
    {
        var indices = new double[steps];
        for (int i = 0; i < steps; i++) indices[i] = i;
        var ratio = ConversionsHelper.FromDoubles<T>(indices);
        var denominator = new T[steps];
        NumOps.Fill(denominator, NumOps.FromDouble(steps - 1));
        NumOps.Divide(ratio, denominator, ratio);
        NumOps.MultiplyScalar(ratio, delta, ratio);
        NumOps.AddScalar(ratio, start, destination);
    }

    /// <summary>
    /// Initializes a scaled linear beta schedule (used by Stable Diffusion).
    /// </summary>
    /// <param name="steps">Number of timesteps.</param>
    /// <remarks>
    /// Scaled linear uses sqrt of linear interpolated values, common in image generation.
    /// </remarks>
    private void InitializeScaledLinearBetaSchedule(int steps)
    {
        var sqrtStart = NumOps.Sqrt(Config.BetaStart);
        var sqrtEnd = NumOps.Sqrt(Config.BetaEnd);
        var delta = NumOps.Subtract(sqrtEnd, sqrtStart);
        var sqrtBetas = new T[steps];
        LinearRamp(steps, sqrtStart, delta, sqrtBetas);
        NumOps.Multiply(sqrtBetas, sqrtBetas, Betas.AsWritableSpan().Slice(0, steps));
    }

    /// <summary>
    /// Initializes a squared cosine beta schedule (improved schedule).
    /// </summary>
    /// <param name="steps">Number of timesteps.</param>
    /// <remarks>
    /// Squared cosine provides smoother noise progression and often better results.
    /// Based on "Improved Denoising Diffusion Probabilistic Models" paper.
    /// </remarks>
    private void InitializeSquaredCosineBetaSchedule(int steps)
    {
        var s = NumOps.FromDouble(0.008); // Small offset to prevent beta from being exactly 0 or 1

        for (int i = 0; i < steps; i++)
        {
            var t1 = NumOps.FromDouble((double)i / steps);
            var t2 = NumOps.FromDouble((double)(i + 1) / steps);

            var cos1 = NumOps.FromDouble(Math.Cos((NumOps.ToDouble(NumOps.Add(t1, s)) / (1.0 + NumOps.ToDouble(s))) * Math.PI / 2));
            var cos2 = NumOps.FromDouble(Math.Cos((NumOps.ToDouble(NumOps.Add(t2, s)) / (1.0 + NumOps.ToDouble(s))) * Math.PI / 2));

            var alphaCumprod1 = NumOps.Multiply(cos1, cos1);
            var alphaCumprod2 = NumOps.Multiply(cos2, cos2);

            var beta = NumOps.Subtract(NumOps.One, NumOps.Divide(alphaCumprod2, alphaCumprod1));
            // Clip beta to [0, 0.999] for numerical stability
            var maxBeta = NumOps.FromDouble(0.999);
            Betas[i] = NumOps.LessThan(beta, NumOps.Zero) ? NumOps.Zero :
                      (NumOps.GreaterThan(beta, maxBeta) ? maxBeta : beta);
        }
    }

    /// <summary>
    /// Computes alpha values and their cumulative products from betas.
    /// </summary>
    private void ComputeAlphas()
    {
        int steps = Config.TrainTimesteps;
        var cumulativeProduct = NumOps.One;

        for (int i = 0; i < steps; i++)
        {
            Alphas[i] = NumOps.Subtract(NumOps.One, Betas[i]);
            cumulativeProduct = NumOps.Multiply(cumulativeProduct, Alphas[i]);
            AlphasCumulativeProduct[i] = cumulativeProduct;
        }
    }

    /// <inheritdoc />
    public virtual void SetTimesteps(int inferenceSteps)
    {
        if (inferenceSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(inferenceSteps), "Inference steps must be positive.");
        if (inferenceSteps > Config.TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(inferenceSteps),
                $"Inference steps ({inferenceSteps}) cannot exceed training timesteps ({Config.TrainTimesteps}).");

        _timesteps = ComputeSpacedTimesteps(inferenceSteps);
    }

    /// <summary>
    /// The fractional linspace timesteps of the current schedule (Euler-family schedulers), or null when the grid is
    /// integral. Same length and order as <see cref="Timesteps"/>.
    /// </summary>
    private double[]? _fractionalTimesteps;

    /// <summary>
    /// The inference timesteps for <see cref="SchedulerConfig{T}.TimestepSpacing"/>, highest first, as diffusers'
    /// <c>set_timesteps</c> builds them.
    /// </summary>
    private protected int[] ComputeSpacedTimesteps(int inferenceSteps)
    {
        int trainSteps = Config.TrainTimesteps;
        int n = inferenceSteps;
        _fractionalTimesteps = null;
        int[] grid;
        if (SpacesOverExtraStep && n == trainSteps
            && Config.TimestepSpacing is TimestepSpacing.Linspace or TimestepSpacing.Leading)
        {
            // Spread over N + 1 points, a full-resolution grid has a stride below one training step: leading's
            // integer stride T / (T + 1) is 0 (every timestep collapses onto the offset) and the rounded linspace
            // repeats entries, so first-match lookups would never advance. The only N distinct training timesteps
            // are all of them.
            grid = new int[n];
            for (int i = 0; i < n; i++)
                grid[i] = trainSteps - 1 - i;
            return grid;
        }

        switch (Config.TimestepSpacing)
        {
            case TimestepSpacing.Linspace:
            {
                int points = SpacesOverExtraStep ? n + 1 : n;
                var values = new double[n];
                for (int i = 0; i < n; i++)
                {
                    int k = points - 1 - i;
                    values[i] = points == 1 ? 0.0 : (double)k * (trainSteps - 1) / (points - 1);
                }
                grid = new int[n];
                for (int i = 0; i < n; i++)
                    grid[i] = (int)Math.Round(values[i], MidpointRounding.ToEven);
                if (InterpolatesFractionalTimesteps)
                    _fractionalTimesteps = values;
                break;
            }
            case TimestepSpacing.Leading:
            {
                int points = SpacesOverExtraStep ? n + 1 : n;
                int ratio = trainSteps / points;
                grid = new int[n];
                for (int i = 0; i < n; i++)
                    grid[i] = (points - 1 - i) * ratio + Config.StepsOffset;
                break;
            }
            default:
                return ComputeTrailingTimesteps(trainSteps, n);
        }

        for (int i = 0; i < grid.Length; i++)
            grid[i] = Math.Min(trainSteps - 1, Math.Max(0, grid[i]));
        return grid;
    }

    /// <summary>
    /// The diffusers <c>timestep_spacing="trailing"</c> grid:
    /// <c>round(arange(trainTimesteps, 0, -trainTimesteps / inferenceSteps)) - 1</c>, highest first.
    /// </summary>
    /// <remarks>
    /// The step ratio is fractional, so every step count reaches the low-noise end of the schedule (an integer
    /// stride of <c>trainTimesteps / inferenceSteps</c> is 1 for every count between half and all of the training
    /// steps, which stopped e.g. a 600-step schedule at t = 400). Rounding is half-to-even, as numpy's.
    /// </remarks>
    private protected static int[] ComputeTrailingTimesteps(int trainTimesteps, int inferenceSteps)
    {
        double stepRatio = (double)trainTimesteps / inferenceSteps;
        var timesteps = new int[inferenceSteps];
        for (int i = 0; i < inferenceSteps; i++)
        {
            int t = (int)Math.Round(trainTimesteps - i * stepRatio, MidpointRounding.ToEven) - 1;
            timesteps[i] = Math.Min(trainTimesteps - 1, Math.Max(0, t));
        }

        return timesteps;
    }

    /// <summary>
    /// alpha_cumprod at <paramref name="timestep"/>, or for -1 (past the last inference timestep) diffusers'
    /// <c>final_alpha_cumprod</c>: 1 under <see cref="SchedulerConfig{T}.SetAlphaToOne"/>, else alpha_cumprod[0].
    /// </summary>
    private protected T AlphaCumprodOrFinal(int timestep)
        => timestep >= 0 ? AlphasCumulativeProduct[timestep]
            : Config.SetAlphaToOne ? NumOps.One : AlphasCumulativeProduct[0];

    /// <summary>
    /// The timestep a step from <paramref name="timestep"/> lands on: the next entry of <see cref="Timesteps"/>,
    /// or -1 after the last one (the fully denoised end, see <see cref="AlphaCumprodOrFinal"/>). A timestep that is not on the grid
    /// falls back to the uniform stride <c>timestep - trainTimesteps / inferenceSteps</c> (diffusers'
    /// <c>previous_timestep</c>).
    /// </summary>
    private protected int GetPreviousTimestep(int timestep)
    {
        var timesteps = _timesteps;
        int index = Array.IndexOf(timesteps, timestep);
        if (index >= 0)
            return index + 1 < timesteps.Length ? timesteps[index + 1] : -1;

        int previous = timestep - Config.TrainTimesteps / Math.Max(1, timesteps.Length);
        return previous < 0 ? -1 : previous;
    }

    /// <summary>
    /// Converts a model output to the predicted clean sample x_0 and the predicted noise epsilon at
    /// <paramref name="timestep"/> according to <see cref="SchedulerConfig{T}.PredictionType"/>, as diffusers'
    /// DDIM/PNDM do: epsilon (x_0 = (x - sqrt(1-a) e) / sqrt(a)), sample (x_0 = output) and v-prediction
    /// (x_0 = sqrt(a) x - sqrt(1-a) v, e = sqrt(a) v + sqrt(1-a) x). When <see cref="SchedulerConfig{T}.ClipSample"/>
    /// is set, x_0 is clipped (epsilon is not recomputed, as diffusers' default use_clipped_model_output=False).
    /// </summary>
    private protected (Vector<T> Original, Vector<T> Epsilon) PredictOriginalAndEpsilon(
        Vector<T> modelOutput, int timestep, Vector<T> sample)
    {
        T alphaCumprod = AlphasCumulativeProduct[timestep];
        T sqrtAlpha = NumOps.Sqrt(alphaCumprod);
        T sqrtOneMinusAlpha = NumOps.Sqrt(NumOps.Subtract(NumOps.One, alphaCumprod));

        Vector<T> original;
        Vector<T> epsilon;
        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                original = modelOutput;
                epsilon = Engine.Divide(Engine.Subtract(sample, Engine.Multiply(original, sqrtAlpha)), sqrtOneMinusAlpha);
                break;
            case DiffusionPredictionType.VPrediction:
                original = Engine.Subtract(Engine.Multiply(sample, sqrtAlpha), Engine.Multiply(modelOutput, sqrtOneMinusAlpha));
                epsilon = Engine.Add(Engine.Multiply(modelOutput, sqrtAlpha), Engine.Multiply(sample, sqrtOneMinusAlpha));
                break;
            default:
                epsilon = modelOutput;
                original = Engine.Divide(Engine.Subtract(sample, Engine.Multiply(modelOutput, sqrtOneMinusAlpha)), sqrtAlpha);
                break;
        }

        return (ClipSampleIfNeeded(original), epsilon);
    }

    /// <inheritdoc />
    public abstract Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null);

    /// <summary>
    /// Computes the Karras-style noise levels sigma_t = sqrt((1 - alpha_cumprod_t) / alpha_cumprod_t) at the
    /// current inference timesteps, followed by a terminal sigma of zero (the diffusers
    /// <c>((1 - alphas_cumprod) / alphas_cumprod) ** 0.5</c> schedule with a trailing 0).
    /// </summary>
    /// <returns>A vector of length <c>Timesteps.Length + 1</c>.</returns>
    [AiDotNet.Attributes.ScalarKernel("per inference step (N scalars) interpolation of the noise level, once per SetTimesteps")]
    private protected Vector<T> ComputeTimestepSigmas()
    {
        var timesteps = Timesteps;
        var fractional = _fractionalTimesteps;
        if (fractional is not null && fractional.Length == timesteps.Length)
        {
            // diffusers' Euler family: np.interp of the training sigma table at the fractional linspace timesteps.
            var interpolated = new Vector<T>(timesteps.Length + 1);
            for (int i = 0; i < fractional.Length; i++)
                interpolated[i] = NumOps.FromDouble(InterpolatedSigma(fractional[i]));
            return interpolated;
        }

        var index = new Tensor<int>(new[] { timesteps.Length }, new Vector<int>(timesteps));
        var alphaCumprod = Engine.TensorIndexSelect(AlphasCumulativeProduct.AsTensor(), index, 0).ToVector();
        var oneMinusAlpha = Engine.Subtract(DiffusionVectorOps.Ones<T>(timesteps.Length), alphaCumprod);
        var sigmas = Engine.Sqrt(Engine.Divide(oneMinusAlpha, alphaCumprod));
        return Vector<T>.Concatenate(sigmas, new Vector<T>(1));
    }

    /// <summary>
    /// diffusers' <c>np.interp</c> of the training sigma table at a fractional timestep.
    /// </summary>
    private double InterpolatedSigma(double t)
    {
        int lo = Math.Max(0, Math.Min((int)Math.Floor(t), AlphasCumulativeProduct.Length - 1));
        int hi = Math.Min(lo + 1, AlphasCumulativeProduct.Length - 1);
        double w = t - lo;
        double sLo = SigmaAt(lo), sHi = SigmaAt(hi);
        return sLo + (w * (sHi - sLo));
    }

    private double SigmaAt(int timestep)
    {
        double a = NumOps.ToDouble(AlphasCumulativeProduct[timestep]);
        return Math.Sqrt((1.0 - a) / a);
    }

    /// <inheritdoc />
    public virtual T GetAlphaCumulativeProduct(int timestep)
    {
        if (timestep < 0 || timestep >= AlphasCumulativeProduct.Length)
            throw new ArgumentOutOfRangeException(nameof(timestep),
                $"Timestep must be between 0 and {AlphasCumulativeProduct.Length - 1}.");

        return AlphasCumulativeProduct[timestep];
    }

    /// <summary>
    /// Batched forward-diffusion (industry-standard batching, HuggingFace diffusers /
    /// DDPM reference): applies a distinct timestep to each batch element instead of
    /// a single timestep to the whole batch. Default implementation delegates to the
    /// scalar <see cref="AddNoise"/> per element for backward compatibility;
    /// concrete schedulers should override with a fused batched implementation for
    /// on-device efficiency.
    /// </summary>
    /// <param name="cleanBatch">Clean samples, shape <c>[B, ...]</c>.</param>
    /// <param name="noiseBatch">Per-element noise, shape <c>[B, ...]</c>.</param>
    /// <param name="timesteps">Per-batch-element timesteps, shape <c>[B]</c>.</param>
    /// <returns>Noised batch, shape matches <paramref name="cleanBatch"/>.</returns>
    public virtual Tensor<T> AddNoiseBatched(Tensor<T> cleanBatch, Tensor<T> noiseBatch, int[] timesteps)
    {
        if (cleanBatch == null) throw new ArgumentNullException(nameof(cleanBatch));
        if (noiseBatch == null) throw new ArgumentNullException(nameof(noiseBatch));
        if (timesteps == null) throw new ArgumentNullException(nameof(timesteps));

        if (cleanBatch.Rank == 0 || cleanBatch.Shape[0] <= 0)
            throw new ArgumentException(
                "cleanBatch must have a non-empty batch dimension.",
                nameof(cleanBatch));
        int batchSize = cleanBatch.Shape[0];

        // Validate full shape parity, not only the batch dim. Without this a
        // noiseBatch of shape [B, smaller...] would pass the leading-dim check
        // and then index beyond its span in the per-element copy loop below.
        if (noiseBatch.Rank != cleanBatch.Rank)
            throw new ArgumentException(
                $"noiseBatch rank {noiseBatch.Rank} does not match cleanBatch rank {cleanBatch.Rank}.",
                nameof(noiseBatch));
        for (int dim = 0; dim < cleanBatch.Rank; dim++)
        {
            if (noiseBatch.Shape[dim] != cleanBatch.Shape[dim])
                throw new ArgumentException(
                    $"noiseBatch shape[{dim}] = {noiseBatch.Shape[dim]} does not match cleanBatch shape[{dim}] = {cleanBatch.Shape[dim]}.",
                    nameof(noiseBatch));
        }
        if (timesteps.Length != batchSize)
            throw new ArgumentException(
                $"timesteps length {timesteps.Length} does not match batch size {batchSize}.",
                nameof(timesteps));

        int perElement = cleanBatch.Length / batchSize;
        var result = new Tensor<T>(cleanBatch._shape);
        var cleanSpan = cleanBatch.AsSpan();
        var noiseSpan = noiseBatch.AsSpan();
        var resultSpan = result.AsWritableSpan();
        for (int b = 0; b < batchSize; b++)
        {
            var cleanVec = new Vector<T>(perElement);
            var noiseVec = new Vector<T>(perElement);
            cleanSpan.Slice(b * perElement, perElement).CopyTo(cleanVec.AsWritableSpan());
            noiseSpan.Slice(b * perElement, perElement).CopyTo(noiseVec.AsWritableSpan());
            var noised = AddNoise(cleanVec, noiseVec, timesteps[b]);
            noised.AsSpan().Slice(0, perElement).CopyTo(resultSpan.Slice(b * perElement, perElement));
        }
        return result;
    }

    /// <inheritdoc />
    public virtual Vector<T> AddNoise(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        if (originalSample == null)
            throw new ArgumentNullException(nameof(originalSample));
        if (noise == null)
            throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));
        if (timestep < 0 || timestep >= AlphasCumulativeProduct.Length)
            throw new ArgumentOutOfRangeException(nameof(timestep));

        // Forward diffusion: x_t = sqrt(alpha_cumprod) * x_0 + sqrt(1 - alpha_cumprod) * noise
        var alphaCumprod = AlphasCumulativeProduct[timestep];
        var sqrtAlphaCumprod = NumOps.Sqrt(alphaCumprod);
        var sqrtOneMinusAlphaCumprod = NumOps.Sqrt(NumOps.Subtract(NumOps.One, alphaCumprod));

        // Vectorized operations using IEngine for GPU acceleration
        var signalPart = Engine.Multiply(originalSample, sqrtAlphaCumprod);
        var noisePart = Engine.Multiply(noise, sqrtOneMinusAlphaCumprod);
        return Engine.Add(signalPart, noisePart);
    }

    /// <summary>
    /// Forward-noises <paramref name="originalSample"/> to the noise level the current inference schedule samples
    /// from at <paramref name="timestep"/>, in the scheduler's sampling coordinates (the start of an image-to-X
    /// loop, diffusers' <c>add_noise</c> / <c>scale_noise</c> at the step index).
    /// </summary>
    /// <remarks>
    /// <see cref="AddNoise"/> stays the training-time forward process on the integer training table. A schedule
    /// whose noise level at a grid timestep is not that table entry (the Euler family's interpolated sigma at a
    /// fractional linspace timestep exposed as its rounded label) starts from the level its own steps consume, so a
    /// correct prediction lands on the clean sample. Off the grid, or without such a level, this is
    /// <see cref="AddNoise"/> converted to the sampling coordinates.
    /// </remarks>
    internal virtual Vector<T> AddNoiseOnSchedule(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        var fractional = _fractionalTimesteps;
        int index = fractional is not null && fractional.Length == _timesteps.Length && this is INoiseSchedulerInputScaling<T>
            ? Array.IndexOf(_timesteps, timestep)
            : -1;
        if (index < 0)
            return DiffusionSamplingSteps.ToSchedulerSampleSpace(this, AddNoise(originalSample, noise, timestep), timestep);

        if (originalSample == null)
            throw new ArgumentNullException(nameof(originalSample));
        if (noise == null)
            throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));

        // Sigma space (x0 + sigma eps), the sampling coordinates of every interpolating scheduler.
        T sigma = NumOps.FromDouble(InterpolatedSigma(fractional![index]));
        return Engine.Add(originalSample, Engine.Multiply(noise, sigma));
    }

    /// <inheritdoc />
    public virtual Dictionary<string, object> GetState()
    {
        return new Dictionary<string, object>
        {
            ["timesteps"] = _timesteps.ToArray(),
            ["train_timesteps"] = Config.TrainTimesteps,
            ["beta_start"] = (Config.BetaStart ?? throw new InvalidOperationException("Config.BetaStart is null where it is required.")),
            ["beta_end"] = (Config.BetaEnd ?? throw new InvalidOperationException("Config.BetaEnd is null where it is required.")),
            ["beta_schedule"] = Config.BetaSchedule.ToString(),
            ["prediction_type"] = Config.PredictionType.ToString()
        };
    }

    /// <inheritdoc />
    public virtual void LoadState(Dictionary<string, object> state)
    {
        if (state.TryGetValue("timesteps", out var timestepsObj) && timestepsObj is int[] timesteps)
        {
            _timesteps = timesteps;
            if (timesteps.Length > 0) RestoreScheduleFromTimesteps();
        }
    }

    /// <summary>
    /// Rebuilds what <see cref="SetTimesteps"/> derives from the timesteps (sigma, alpha and log-SNR tables, solver
    /// orders) after <see cref="LoadState"/> restored them, and starts the solver history afresh.
    /// </summary>
    /// <remarks>
    /// The state carries the timesteps but not the tables derived from them, so a scheduler loaded from it (a model's
    /// clone, a resumed checkpoint) used to throw "not initialized" on its first step instead of stepping like the
    /// scheduler it was saved from. The default does nothing: a scheduler that derives nothing needs nothing rebuilt.
    /// </remarks>
    private protected virtual void RestoreScheduleFromTimesteps()
    {
    }

    /// <summary>
    /// Validates common step parameters.
    /// </summary>
    /// <param name="modelOutput">The model output to validate.</param>
    /// <param name="sample">The sample to validate.</param>
    /// <param name="timestep">The timestep to validate.</param>
    /// <exception cref="ArgumentNullException">Thrown when modelOutput or sample is null.</exception>
    /// <exception cref="ArgumentException">Thrown when lengths don't match.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when timestep is out of range.</exception>
    protected void ValidateStepParameters(Vector<T> modelOutput, Vector<T> sample, int timestep)
    {
        if (modelOutput == null)
            throw new ArgumentNullException(nameof(modelOutput));
        if (sample == null)
            throw new ArgumentNullException(nameof(sample));
        if (modelOutput.Length != sample.Length)
            throw new ArgumentException("Model output and sample must have the same length.", nameof(modelOutput));
        if (timestep < 0 || timestep >= AlphasCumulativeProduct.Length)
            throw new ArgumentOutOfRangeException(nameof(timestep),
                $"Timestep must be between 0 and {AlphasCumulativeProduct.Length - 1}.");
    }

    /// <summary>
    /// Clips sample values to [-1, 1] if configured.
    /// </summary>
    /// <param name="sample">The sample to potentially clip.</param>
    /// <returns>The clipped sample if ClipSample is true, otherwise the original sample.</returns>
    protected Vector<T> ClipSampleIfNeeded(Vector<T> sample)
    {
        if (!Config.ClipSample)
            return sample;

        // Vectorized clamp using IEngine for GPU acceleration
        var negOne = NumOps.Negate(NumOps.One);
        return Engine.Clamp(sample, negOne, NumOps.One);
    }
}
