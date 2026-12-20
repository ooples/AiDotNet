using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// DPM-Solver++ singlestep scheduler (second order), as diffusers' <c>DPMSolverSinglestepScheduler</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DPM-Solver++ (2S) takes each second-order step in two sampler calls: a first-order step to an intermediate
/// timestep, where the model is evaluated, followed by a second-order step from the same starting sample that uses
/// both stored model outputs. The orders follow diffusers' <c>solver_order=2</c> with <c>lower_order_final</c>:
/// [1, 2, 1, 2, ..., 1] (an even step count ends [..., 1, 1]); the last step always goes to sigma = 0 with order 1.
/// </para>
/// <para>
/// <b>For Beginners:</b> Like DPM++ 2M this is a fast, deterministic, second-order sampler (20-30 steps work well),
/// but instead of reusing the previous step's prediction it pairs up steps: the first of a pair looks ahead, the
/// second uses that look-ahead to take a more accurate step from where the pair began.
/// </para>
/// <para>
/// The sample lives in variance-preserving space (x_t = alpha_t x_0 + sigma_t eps), like DDIM and DPM++ 2M, so no
/// input scaling is needed.
/// </para>
/// <para>
/// <b>Reference:</b> Lu et al., "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models", NeurIPS 2022
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class DPMSolverSinglestepScheduler<T> : NoiseSchedulerBase<T>
{
    /// <inheritdoc />
    /// <remarks>diffusers spaces this scheduler's linspace / leading grids over N + 1 points and drops the last.</remarks>
    private protected override bool SpacesOverExtraStep => true;

    /// <summary>
    /// The k-diffusion sigmas sqrt((1 - alpha_cumprod) / alpha_cumprod) at the inference timesteps, followed by 0.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _sigmas;

    // The data predictions of the previous and current calls (diffusers' model_outputs[-2], [-1]).
    private Vector<T>? _previousDataPrediction;
    private Vector<T>? _currentDataPrediction;

    // The sample a singlestep pair starts from (diffusers' self.sample).
    private Vector<T>? _pairStartSample;

    private int[] _orders = Array.Empty<int>();

    /// <summary>
    /// Initializes a new instance of the DPM-Solver++ singlestep scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler.</param>
    /// <param name="seed">Unused: the solver is deterministic. Kept for source compatibility.</param>
    public DPMSolverSinglestepScheduler(SchedulerConfig<T> config, int? seed = null) : base(config)
    {
        _ = seed;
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
        _sigmas = SchedulerTensorOps.KarrasSigmas(AlphasCumulativeProduct, Timesteps);
        _orders = ComputeOrders(Timesteps.Length);
        _previousDataPrediction = null;
        _currentDataPrediction = null;
        _pairStartSample = null;
    }

    /// <summary>
    /// diffusers' <c>get_order_list</c> for <c>solver_order=2</c>, <c>lower_order_final=True</c> and
    /// <c>final_sigmas_type="zero"</c>.
    /// </summary>
    private static int[] ComputeOrders(int steps)
    {
        var orders = new int[steps];
        int pairs = steps % 2 == 0 ? (steps / 2) - 1 : steps / 2;
        for (int i = 0; i < steps; i++)
            orders[i] = i < 2 * pairs && i % 2 == 1 ? 2 : 1;
        return orders;
    }

    /// <summary>
    /// Performs one DPM-Solver++ singlestep call.
    /// </summary>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        var sigmas = _sigmas
            ?? throw new InvalidOperationException("Sigmas not initialized. Call SetTimesteps() before Step().");

        int stepIndex = FindTimestepIndex(timestep);
        var dataPrediction = ConvertToDataPrediction(modelOutput, sample, sigmas[stepIndex]);
        _previousDataPrediction = _currentDataPrediction;
        _currentDataPrediction = dataPrediction;

        // A schedule entered mid-way (img2img) has no stored output yet, so it starts with order 1.
        int order = stepIndex < _orders.Length ? _orders[stepIndex] : 1;
        if (order == 2 && (_previousDataPrediction is null || _pairStartSample is null || stepIndex < 1))
            order = 1;
        if (order == 2 && NumOps.Equals(sigmas[stepIndex + 1], NumOps.Zero))
            order = 1;

        if (order == 1)
        {
            _pairStartSample = sample;
            return FirstOrderUpdate(dataPrediction, sample, sigmas[stepIndex], sigmas[stepIndex + 1]);
        }

        return SecondOrderUpdate(sigmas, stepIndex);
    }

    /// <summary>The variance-preserving (alpha_t, sigma_t) of a k-diffusion sigma.</summary>
    private static (double Alpha, double Sigma) AlphaSigma(T sigma)
    {
        double s = NumOps.ToDouble(sigma);
        double alpha = 1.0 / Math.Sqrt((s * s) + 1.0);
        return (alpha, s * alpha);
    }

    private Vector<T> ConvertToDataPrediction(Vector<T> modelOutput, Vector<T> sample, T sigma)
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

        return ClipSampleIfNeeded(x0);
    }

    private Vector<T> FirstOrderUpdate(Vector<T> dataPrediction, Vector<T> sample, T sigmaFrom, T sigmaTo)
    {
        // The step to sigma = 0 lands on the data prediction (the limit of the update below).
        if (NumOps.Equals(sigmaTo, NumOps.Zero))
            return dataPrediction;

        var (alphaT, sigmaT) = AlphaSigma(sigmaTo);
        var (alphaS, sigmaS) = AlphaSigma(sigmaFrom);
        double h = (Math.Log(alphaT) - Math.Log(sigmaT)) - (Math.Log(alphaS) - Math.Log(sigmaS));

        // x_t = (sigma_t / sigma_s) x_s - alpha_t (e^{-h} - 1) x0
        return Engine.Subtract(
            Engine.Multiply(sample, NumOps.FromDouble(sigmaT / sigmaS)),
            Engine.Multiply(dataPrediction, NumOps.FromDouble(alphaT * (Math.Exp(-h) - 1.0))));
    }

    private Vector<T> SecondOrderUpdate(Vector<T> sigmas, int stepIndex)
    {
        var sample = _pairStartSample ?? throw new InvalidOperationException("Second-order step without a start sample.");
        var m0 = _currentDataPrediction ?? throw new InvalidOperationException("Missing current model output.");
        var m1 = _previousDataPrediction ?? throw new InvalidOperationException("Missing previous model output.");

        var (alphaT, sigmaT) = AlphaSigma(sigmas[stepIndex + 1]);
        var (alphaS0, sigmaS0) = AlphaSigma(sigmas[stepIndex]);
        var (alphaS1, sigmaS1) = AlphaSigma(sigmas[stepIndex - 1]);
        double lambdaT = Math.Log(alphaT) - Math.Log(sigmaT);
        double lambdaS0 = Math.Log(alphaS0) - Math.Log(sigmaS0);
        double lambdaS1 = Math.Log(alphaS1) - Math.Log(sigmaS1);

        double h = lambdaT - lambdaS1;
        double r0 = (lambdaS0 - lambdaS1) / h;
        double expTerm = alphaT * (Math.Exp(-h) - 1.0);

        // Midpoint DPM-Solver++(2S): D0 = m1, D1 = (m0 - m1) / r0,
        // x_t = (sigma_t / sigma_s1) x_s1 - alpha_t (e^{-h} - 1) D0 - 0.5 alpha_t (e^{-h} - 1) D1
        var d1 = Engine.Multiply(Engine.Subtract(m0, m1), NumOps.FromDouble(1.0 / r0));
        var result = Engine.Multiply(sample, NumOps.FromDouble(sigmaT / sigmaS1));
        result = Engine.Subtract(result, Engine.Multiply(m1, NumOps.FromDouble(expTerm)));
        return Engine.Subtract(result, Engine.Multiply(d1, NumOps.FromDouble(0.5 * expTerm)));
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
    /// Creates a DPM-Solver++ singlestep scheduler with default Stable Diffusion settings.
    /// </summary>
    public static DPMSolverSinglestepScheduler<T> CreateDefault(int? seed = null)
    {
        return new DPMSolverSinglestepScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion(), seed);
    }
}
