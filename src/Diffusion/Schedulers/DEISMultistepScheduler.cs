using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Diffusion Exponential Integrator Sampler (DEIS) for fast diffusion model sampling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DEIS uses exponential integrators with polynomial extrapolation to solve
/// the diffusion ODE. It achieves high-quality samples with very few steps
/// by leveraging the exponential structure of the diffusion process.
/// </para>
/// <para>
/// <b>For Beginners:</b> DEIS is a smart math-based sampler:
///
/// The key insight is that the diffusion ODE has an exponential structure.
/// By using exponential integrators (which are exact for exponential functions),
/// DEIS captures more of the solution's behavior in fewer steps.
///
/// Key characteristics:
/// - Multi-step method (orders 1-3)
/// - Uses exponential integrator formulas
/// - Excellent quality at low step counts (10-20 steps)
/// - Deterministic: same seed always produces the same result
/// - Stores derivative history like LMS, but uses exponential interpolation
///
/// Think of it like: instead of approximating a curve with straight lines (Euler)
/// or polynomials (LMS), DEIS uses exponentials which better match the
/// diffusion process's natural shape.
/// </para>
/// <para>
/// <b>Reference:</b> Zhang and Chen, "Fast Sampling of Diffusion Models with Exponential Integrator", ICLR 2023
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class DEISMultistepScheduler<T> : NoiseSchedulerBase<T>
{
    /// <inheritdoc />
    /// <remarks>diffusers spaces this scheduler's linspace / leading grids over N + 1 points and drops the last.</remarks>
    private protected override bool SpacesOverExtraStep => true;

    /// <summary>
    /// The k-diffusion sigmas sqrt((1 - alpha_cumprod) / alpha_cumprod) at the inference timesteps, followed by the
    /// sigma of training timestep 0 (diffusers' <c>sigma_last</c>), from which the variance-preserving
    /// alpha_t = 1 / sqrt(sigma^2 + 1) and sigma_t = sigma alpha_t are formed.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _sigmas;

    // Epsilon-form model outputs of the most recent steps, oldest first (diffusers' model_outputs).
    private readonly List<Vector<T>> _modelOutputHistory = [];
    private readonly int _order;
    private int _lowerOrderNums;

    /// <summary>
    /// Initializes a new instance of the DEIS multistep scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler.</param>
    /// <param name="order">Order of the DEIS method (1-3). Higher orders are more accurate.</param>
    public DEISMultistepScheduler(SchedulerConfig<T> config, int order = 3) : base(config)
    {
        _order = Math.Max(1, Math.Min(3, order));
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
        _modelOutputHistory.Clear();
        _lowerOrderNums = 0;
    }

    private void ComputeSigmas()
    {
        var sigmas = SchedulerTensorOps.KarrasSigmas(AlphasCumulativeProduct, Timesteps);
        T alphaCumprod0 = AlphasCumulativeProduct[0];
        sigmas[sigmas.Length - 1] = NumOps.Sqrt(NumOps.Divide(NumOps.Subtract(NumOps.One, alphaCumprod0), alphaCumprod0));
        _sigmas = sigmas;
    }

    /// <summary>
    /// Performs one DEIS (log-rho multistep) denoising step, as diffusers' <c>DEISMultistepScheduler</c>.
    /// </summary>
    /// <remarks>
    /// The sample lives in variance-preserving space (x_t = alpha_t x_0 + sigma_t eps). The model output is
    /// converted to x_0 for its prediction type and then to the epsilon form (x_t - alpha_t x_0) / sigma_t. The
    /// first-order update is x_t = (alpha_t / alpha_s) x_s - sigma_t (e^h - 1) eps_s with h = lambda_t - lambda_s and
    /// lambda = log(alpha / sigma); the second and third orders integrate the Lagrange polynomial of the stored
    /// epsilons in rho = sigma / alpha. As with diffusers' <c>lower_order_final</c>, schedules shorter than 15 steps
    /// take a first-order last step and at most a second-order step before it.
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        var sigmas = _sigmas
            ?? throw new InvalidOperationException("Sigmas not initialized. Call SetTimesteps() before Step().");

        int stepIndex = FindTimestepIndex(timestep);
        int count = Timesteps.Length;
        bool lowerOrderFinal = stepIndex == count - 1 && count < 15;
        bool lowerOrderSecond = stepIndex == count - 2 && count < 15;

        var epsilon = ConvertToEpsilon(modelOutput, sample, sigmas[stepIndex]);
        _modelOutputHistory.Add(epsilon);
        while (_modelOutputHistory.Count > _order)
            _modelOutputHistory.RemoveAt(0);

        Vector<T> prevSample;
        if (_order == 1 || _lowerOrderNums < 1 || lowerOrderFinal || stepIndex < 1)
            prevSample = FirstOrderUpdate(epsilon, sample, sigmas, stepIndex);
        else if (_order == 2 || _lowerOrderNums < 2 || lowerOrderSecond || stepIndex < 2)
            prevSample = SecondOrderUpdate(sample, sigmas, stepIndex);
        else
            prevSample = ThirdOrderUpdate(sample, sigmas, stepIndex);

        if (_lowerOrderNums < _order)
            _lowerOrderNums++;

        return prevSample;
    }

    /// <summary>The variance-preserving (alpha_t, sigma_t) of a k-diffusion sigma.</summary>
    private static (double Alpha, double Sigma) AlphaSigma(T sigma)
    {
        double s = NumOps.ToDouble(sigma);
        double alpha = 1.0 / Math.Sqrt((s * s) + 1.0);
        return (alpha, s * alpha);
    }

    private Vector<T> ConvertToEpsilon(Vector<T> modelOutput, Vector<T> sample, T sigma)
    {
        var (alphaT, sigmaT) = AlphaSigma(sigma);
        Vector<T> x0;
        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                x0 = modelOutput;
                break;

            case DiffusionPredictionType.VPrediction:
                // x0 = alpha_t x_t - sigma_t v
                x0 = Engine.Subtract(
                    Engine.Multiply(sample, NumOps.FromDouble(alphaT)),
                    Engine.Multiply(modelOutput, NumOps.FromDouble(sigmaT)));
                break;

            default: // Epsilon: x0 = (x_t - sigma_t eps) / alpha_t
                x0 = Engine.Divide(
                    Engine.Subtract(sample, Engine.Multiply(modelOutput, NumOps.FromDouble(sigmaT))),
                    NumOps.FromDouble(alphaT));
                break;
        }

        x0 = ClipSampleIfNeeded(x0);

        // eps = (x_t - alpha_t x0) / sigma_t
        return Engine.Divide(
            Engine.Subtract(sample, Engine.Multiply(x0, NumOps.FromDouble(alphaT))),
            NumOps.FromDouble(sigmaT));
    }

    private Vector<T> FirstOrderUpdate(Vector<T> epsilon, Vector<T> sample, Vector<T> sigmas, int stepIndex)
    {
        var (alphaT, sigmaT) = AlphaSigma(sigmas[stepIndex + 1]);
        var (alphaS, sigmaS) = AlphaSigma(sigmas[stepIndex]);
        double h = (Math.Log(alphaT) - Math.Log(sigmaT)) - (Math.Log(alphaS) - Math.Log(sigmaS));

        // x_t = (alpha_t / alpha_s) x_s - sigma_t (e^h - 1) eps
        return Engine.Subtract(
            Engine.Multiply(sample, NumOps.FromDouble(alphaT / alphaS)),
            Engine.Multiply(epsilon, NumOps.FromDouble(sigmaT * (Math.Exp(h) - 1.0))));
    }

    private Vector<T> SecondOrderUpdate(Vector<T> sample, Vector<T> sigmas, int stepIndex)
    {
        var (alphaT, sigmaT) = AlphaSigma(sigmas[stepIndex + 1]);
        var (alphaS0, sigmaS0) = AlphaSigma(sigmas[stepIndex]);
        var (alphaS1, sigmaS1) = AlphaSigma(sigmas[stepIndex - 1]);
        double rhoT = sigmaT / alphaT, rhoS0 = sigmaS0 / alphaS0, rhoS1 = sigmaS1 / alphaS1;

        // Integrate[(log(t) - log(c)) / (log(b) - log(c)), {t}]
        static double Ind(double t, double b, double c)
            => t * (-Math.Log(c) + Math.Log(t) - 1.0) / (Math.Log(b) - Math.Log(c));

        double coef1 = Ind(rhoT, rhoS0, rhoS1) - Ind(rhoS0, rhoS0, rhoS1);
        double coef2 = Ind(rhoT, rhoS1, rhoS0) - Ind(rhoS0, rhoS1, rhoS0);

        var m0 = _modelOutputHistory[_modelOutputHistory.Count - 1];
        var m1 = _modelOutputHistory[_modelOutputHistory.Count - 2];

        // x_t = alpha_t (x_s / alpha_s0 + coef1 m0 + coef2 m1)
        var inner = Engine.Multiply(sample, NumOps.FromDouble(1.0 / alphaS0));
        inner = Engine.Add(inner, Engine.Multiply(m0, NumOps.FromDouble(coef1)));
        inner = Engine.Add(inner, Engine.Multiply(m1, NumOps.FromDouble(coef2)));
        return Engine.Multiply(inner, NumOps.FromDouble(alphaT));
    }

    private Vector<T> ThirdOrderUpdate(Vector<T> sample, Vector<T> sigmas, int stepIndex)
    {
        var (alphaT, sigmaT) = AlphaSigma(sigmas[stepIndex + 1]);
        var (alphaS0, sigmaS0) = AlphaSigma(sigmas[stepIndex]);
        var (alphaS1, sigmaS1) = AlphaSigma(sigmas[stepIndex - 1]);
        var (alphaS2, sigmaS2) = AlphaSigma(sigmas[stepIndex - 2]);
        double rhoT = sigmaT / alphaT, rhoS0 = sigmaS0 / alphaS0, rhoS1 = sigmaS1 / alphaS1, rhoS2 = sigmaS2 / alphaS2;

        // Integrate[(log(t) - log(c))(log(t) - log(d)) / ((log(b) - log(c))(log(b) - log(d))), {t}]
        static double Ind(double t, double b, double c, double d)
        {
            double lt = Math.Log(t), lb = Math.Log(b), lc = Math.Log(c), ld = Math.Log(d);
            double numerator = t * ((lc * (ld - lt + 1.0)) - (ld * lt) + ld + (lt * lt) - (2.0 * lt) + 2.0);
            return numerator / ((lb - lc) * (lb - ld));
        }

        double coef1 = Ind(rhoT, rhoS0, rhoS1, rhoS2) - Ind(rhoS0, rhoS0, rhoS1, rhoS2);
        double coef2 = Ind(rhoT, rhoS1, rhoS2, rhoS0) - Ind(rhoS0, rhoS1, rhoS2, rhoS0);
        double coef3 = Ind(rhoT, rhoS2, rhoS0, rhoS1) - Ind(rhoS0, rhoS2, rhoS0, rhoS1);

        int n = _modelOutputHistory.Count;
        var m0 = _modelOutputHistory[n - 1];
        var m1 = _modelOutputHistory[n - 2];
        var m2 = _modelOutputHistory[n - 3];

        // x_t = alpha_t (x_s / alpha_s0 + coef1 m0 + coef2 m1 + coef3 m2)
        var inner = Engine.Multiply(sample, NumOps.FromDouble(1.0 / alphaS0));
        inner = Engine.Add(inner, Engine.Multiply(m0, NumOps.FromDouble(coef1)));
        inner = Engine.Add(inner, Engine.Multiply(m1, NumOps.FromDouble(coef2)));
        inner = Engine.Add(inner, Engine.Multiply(m2, NumOps.FromDouble(coef3)));
        return Engine.Multiply(inner, NumOps.FromDouble(alphaT));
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
    /// Creates a DEIS scheduler with default Stable Diffusion settings.
    /// </summary>
    public static DEISMultistepScheduler<T> CreateDefault()
    {
        return new DEISMultistepScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion());
    }
}
