using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// DPM-Solver++ multistep in the EDM formulation (Karras et al. 2022), as diffusers'
/// <c>EDMDPMSolverMultistepScheduler</c>: Karras noise levels, EDM preconditioning and continuous model timesteps.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The sample lives in sigma space, x = x_0 + sigma n. The noise levels are the Karras schedule
/// sigma_i = (sigma_max^(1/rho) + i / (N - 1) (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho followed by 0, and sampling
/// starts from noise of standard deviation sqrt(sigma_max^2 + 1). The denoiser sees c_in x with
/// c_in = 1 / sqrt(sigma^2 + sigma_data^2) at the continuous timestep c_noise = ln(sigma) / 4, and its output F becomes
/// the clean estimate D = c_skip x + c_out F with c_skip = sigma_data^2 / (sigma^2 + sigma_data^2) and
/// c_out = (+/-) sigma sigma_data / sqrt(sigma^2 + sigma_data^2) (epsilon / v-prediction). The update is DPM-Solver++
/// (2M, midpoint) with alpha_t = 1 and lambda = -ln(sigma); the first step and the step onto sigma = 0 are first order.
/// </para>
/// <para>
/// Integer timesteps index the schedule: the training timestep t has noise level sigma at Karras position
/// 1 - t / (T - 1), and inference timestep i of N is round((T - 1)(1 - i / (N - 1))). The diffusion model hands the
/// denoiser <c>c_noise</c> for each one (the noise predictor's continuous-timestep path).
/// </para>
/// <para>
/// <b>For Beginners:</b> Playground v2.5 was trained in the EDM framework, where the noise level is measured directly
/// (sigma, from 80 down to 0.002) rather than by an integer step. This scheduler samples that model the way it was
/// trained: it scales the input, tells the network the (log) noise level, and combines the network's output with the
/// sample before each solver step.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class EDMDPMSolverMultistepScheduler<T> : NoiseSchedulerBase<T>, INoiseSchedulerInputScaling<T>,
    IContinuousModelTimesteps
{
    private readonly double _sigmaMin;
    private readonly double _sigmaMax;
    private readonly double _sigmaData;
    private readonly double _rho;
    private readonly int _solverOrder;

    /// <summary>The noise level of each inference step, then the final 0.</summary>
    private double[] _sigmas = Array.Empty<double>();

    private readonly List<Vector<T>> _modelOutputs = new();
    private int _stepIndex;
    private int _lowerOrderNums;

    /// <summary>
    /// Initializes a new EDM DPM-Solver++ multistep scheduler.
    /// </summary>
    /// <param name="config">The scheduler configuration; its training timesteps index the schedule and its prediction
    /// type (epsilon or v-prediction) selects c_out. Its betas are not used.</param>
    /// <param name="sigmaMin">The smallest noise level (diffusers' <c>sigma_min</c>, default 0.002).</param>
    /// <param name="sigmaMax">The largest noise level (<c>sigma_max</c>, default 80).</param>
    /// <param name="sigmaData">The data standard deviation of the preconditioning (<c>sigma_data</c>, default 0.5).</param>
    /// <param name="rho">The Karras schedule exponent (<c>rho</c>, default 7).</param>
    /// <param name="solverOrder">The multistep order (<c>solver_order</c>, default 2), 1 or 2.</param>
    /// <exception cref="ArgumentOutOfRangeException">A noise level or setting is not positive and finite, sigma_min is
    /// not below sigma_max, or the order is not 1 or 2.</exception>
    /// <exception cref="ArgumentException">The prediction type is sample prediction, which EDM does not define.</exception>
    public EDMDPMSolverMultistepScheduler(
        SchedulerConfig<T> config,
        double sigmaMin = 0.002,
        double sigmaMax = 80.0,
        double sigmaData = 0.5,
        double rho = 7.0,
        int solverOrder = 2)
        : base(config)
    {
        if (!(sigmaMin > 0) || double.IsInfinity(sigmaMin))
            throw new ArgumentOutOfRangeException(nameof(sigmaMin), sigmaMin, "sigma_min must be a positive finite number.");
        if (!(sigmaMax > sigmaMin) || double.IsInfinity(sigmaMax))
            throw new ArgumentOutOfRangeException(nameof(sigmaMax), sigmaMax, "sigma_max must be finite and above sigma_min.");
        if (!(sigmaData > 0) || double.IsInfinity(sigmaData))
            throw new ArgumentOutOfRangeException(nameof(sigmaData), sigmaData, "sigma_data must be a positive finite number.");
        if (!(rho > 0) || double.IsInfinity(rho))
            throw new ArgumentOutOfRangeException(nameof(rho), rho, "rho must be a positive finite number.");
        if (solverOrder < 1 || solverOrder > 2)
            throw new ArgumentOutOfRangeException(nameof(solverOrder), solverOrder, "The solver order must be 1 or 2.");
        if (config.PredictionType == DiffusionPredictionType.Sample)
            throw new ArgumentException("EDM preconditioning is defined for epsilon and v-prediction.", nameof(config));

        _sigmaMin = sigmaMin;
        _sigmaMax = sigmaMax;
        _sigmaData = sigmaData;
        _rho = rho;
        _solverOrder = solverOrder;
    }

    /// <summary>The Karras noise level at position <paramref name="ramp"/> in [0, 1] (0 = sigma_max).</summary>
    private double Karras(double ramp)
    {
        double maxInv = Math.Pow(_sigmaMax, 1.0 / _rho);
        double minInv = Math.Pow(_sigmaMin, 1.0 / _rho);
        return Math.Pow(maxInv + (ramp * (minInv - maxInv)), _rho);
    }

    /// <summary>The noise level of integer timestep <paramref name="timestep"/>: its inference level when on the grid.</summary>
    private double SigmaOf(int timestep)
    {
        int index = Array.IndexOf(Timesteps, timestep);
        if (index >= 0 && index < _sigmas.Length - 1) return _sigmas[index];
        int last = Config.TrainTimesteps - 1;
        return Karras(1.0 - ((double)Math.Max(0, Math.Min(timestep, last)) / last));
    }

    /// <inheritdoc />
    public override void SetTimesteps(int inferenceSteps)
    {
        base.SetTimesteps(inferenceSteps);
        int n = inferenceSteps;
        int last = Config.TrainTimesteps - 1;
        _sigmas = new double[n + 1];
        var timesteps = new int[n];
        for (int i = 0; i < n; i++)
        {
            double ramp = n == 1 ? 0.0 : (double)i / (n - 1);
            _sigmas[i] = Karras(ramp);
            int t = (int)Math.Round(last * (1.0 - ramp));
            if (i > 0) t = Math.Min(t, timesteps[i - 1] - 1);
            timesteps[i] = Math.Max(0, t);
        }
        _sigmas[n] = 0.0; // final_sigmas_type "zero"
        SetTimestepArray(timesteps);
        _modelOutputs.Clear();
        _stepIndex = 0;
        _lowerOrderNums = 0;
    }

    /// <inheritdoc />
    /// <remarks>sqrt(sigma_max^2 + 1), diffusers' <c>init_noise_sigma</c>.</remarks>
    public T InitialNoiseSigma => NumOps.FromDouble(Math.Sqrt((_sigmaMax * _sigmaMax) + 1.0));

    /// <inheritdoc />
    /// <remarks>c_in x = x / sqrt(sigma^2 + sigma_data^2).</remarks>
    public Tensor<T> ScaleModelInput(Tensor<T> sample, int timestep)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        double sigma = SigmaOf(timestep);
        return Engine.TensorMultiplyScalar(sample, NumOps.FromDouble(1.0 / Math.Sqrt((sigma * sigma) + (_sigmaData * _sigmaData))));
    }

    /// <inheritdoc />
    /// <remarks>EDM's c_noise = ln(sigma) / 4.</remarks>
    double IContinuousModelTimesteps.ModelTimestep(int timestep) => 0.25 * Math.Log(SigmaOf(timestep));

    /// <inheritdoc />
    /// <remarks>1 / (1 + sigma^2): the variance-preserving view of the sigma-space sample.</remarks>
    public override T GetAlphaCumulativeProduct(int timestep)
    {
        double sigma = SigmaOf(timestep);
        return NumOps.FromDouble(1.0 / (1.0 + (sigma * sigma)));
    }

    /// <inheritdoc />
    /// <remarks>
    /// The variance-preserving sample (x_0 + sigma n) / sqrt(1 + sigma^2), as every sigma-space scheduler reports its
    /// forward process; dividing by sqrt(alpha_cumprod) recovers x_0 + sigma n.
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

    /// <inheritdoc />
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);
        if (_sigmas.Length == 0)
            throw new InvalidOperationException("Call SetTimesteps() before Step().");
        int steps = _sigmas.Length - 1;
        if (_stepIndex >= steps)
            throw new InvalidOperationException("Every inference step has been taken; call SetTimesteps() to start again.");

        double sigma = _sigmas[_stepIndex];
        double sd2 = _sigmaData * _sigmaData;
        double cSkip = sd2 / ((sigma * sigma) + sd2);
        double cOut = sigma * _sigmaData / Math.Sqrt((sigma * sigma) + sd2);
        if (Config.PredictionType == DiffusionPredictionType.VPrediction) cOut = -cOut;
        var denoised = ClipSampleIfNeeded(Engine.Add(Engine.Multiply(sample, NumOps.FromDouble(cSkip)),
            Engine.Multiply(modelOutput, NumOps.FromDouble(cOut))));

        _modelOutputs.Add(denoised);
        if (_modelOutputs.Count > _solverOrder) _modelOutputs.RemoveAt(0);

        double sigmaNext = _sigmas[_stepIndex + 1];
        bool lowerOrderFinal = _stepIndex == steps - 1; // final_sigmas_type "zero"
        Vector<T> prev;
        if (sigmaNext == 0.0)
        {
            prev = denoised;
        }
        else
        {
            double h = Math.Log(sigma) - Math.Log(sigmaNext); // lambda_t - lambda_s with lambda = -ln(sigma)
            double expm1 = Math.Exp(-h) - 1.0;
            prev = Engine.Subtract(Engine.Multiply(sample, NumOps.FromDouble(sigmaNext / sigma)),
                Engine.Multiply(denoised, NumOps.FromDouble(expm1)));
            if (_solverOrder == 2 && _lowerOrderNums >= 1 && !lowerOrderFinal)
            {
                // Midpoint 2M: D1 = (m0 - m1) / r0, r0 = h_0 / h; x -= 0.5 (e^-h - 1) D1.
                double sigmaPrev = _sigmas[_stepIndex - 1];
                double h0 = Math.Log(sigmaPrev) - Math.Log(sigma);
                double r0 = h0 / h;
                var d1 = Engine.Multiply(Engine.Subtract(denoised, _modelOutputs[0]), NumOps.FromDouble(1.0 / r0));
                prev = Engine.Subtract(prev, Engine.Multiply(d1, NumOps.FromDouble(0.5 * expm1)));
            }
        }

        if (_lowerOrderNums < _solverOrder) _lowerOrderNums++;
        _stepIndex++;
        return prev;
    }

    /// <inheritdoc />
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["scheduler_type"] = "EDMDPMSolverMultistep";
        state["sigma_min"] = _sigmaMin;
        state["sigma_max"] = _sigmaMax;
        state["sigma_data"] = _sigmaData;
        state["rho"] = _rho;
        state["solver_order"] = _solverOrder;
        state["step_index"] = _stepIndex;
        return state;
    }
}

/// <summary>
/// A scheduler whose denoiser timesteps are continuous: each integer timestep of its schedule stands for a real
/// model timestep (EDM's c_noise), which the diffusion model hands the noise predictor.
/// </summary>
internal interface IContinuousModelTimesteps
{
    /// <summary>The continuous timestep the denoiser embeds at integer timestep <paramref name="timestep"/>.</summary>
    double ModelTimestep(int timestep);
}
