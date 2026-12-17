using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// The UniPC multistep scheduler as diffusers' <c>UniPCMultistepScheduler</c>: the data-prediction (<c>predict_x0</c>)
/// UniP-B(h) predictor with the UniC corrector, <c>solver_type="bh2"</c>, <c>lower_order_final</c>, on either the
/// variance-preserving schedule or, with flow sigmas, the rectified-flow path (Wan 2.1 / 2.2).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Each step first corrects the sample just produced with the new model evaluation (UniC), then predicts the next
/// sample from the last <c>solverOrder</c> data predictions (UniP). With B(h) = e^h - 1 (bh2) and order 2 the predictor
/// weight is 1/2; higher orders solve the small Vandermonde system of the paper.
/// </para>
/// <para>
/// With <c>useFlowSigmas</c> the noise level of a sample is the flow time sigma (x = (1 - sigma) x_0 + sigma noise):
/// alpha = 1 - sigma, the model output is the flow velocity (diffusers' <c>prediction_type="flow_prediction"</c>, here
/// <see cref="DiffusionPredictionType.VPrediction"/>) and x_0 = x - sigma v. The inference grid is
/// linspace(1, 1 / T, N + 1)[:-1] shifted by <c>flowShift</c> (shift sigma / (1 + (shift - 1) sigma)), the first level
/// nudged to 1 - 1e-6 so its log-SNR is finite. Without flow sigmas the grid follows
/// <see cref="SchedulerConfig{T}.TimestepSpacing"/> on the VP schedule and epsilon, v and sample predictions convert as
/// diffusers does.
/// </para>
/// <para>
/// <b>For Beginners:</b> A "guess and check" sampler: it guesses the next, cleaner sample from the last few
/// predictions, then uses the next model call to correct that guess before guessing again. It gets good images in
/// 10-30 steps. Wan's checkpoints ship with this sampler on their flow path.
/// </para>
/// <para>
/// <b>Reference:</b> Zhao et al., "UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models",
/// NeurIPS 2023.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class UniPCMultistepScheduler<T> : NoiseSchedulerBase<T>, INoiseSchedulerTrainingTarget<T>
{
    private readonly int _solverOrder;
    private readonly bool _useFlowSigmas;
    private readonly double _flowShift;

    /// <summary>The noise level of each inference step, then the final 0.</summary>
    private double[] _sigmas = Array.Empty<double>();

    private readonly List<Vector<T>> _modelOutputs = new();
    private Vector<T>? _lastSample;
    private int _stepIndex;
    private int _lowerOrderNums;
    private int _thisOrder = 1;

    /// <inheritdoc />
    /// <remarks>diffusers spaces this scheduler's linspace / leading grids over N + 1 points and drops the last.</remarks>
    private protected override bool SpacesOverExtraStep => true;

    /// <summary>
    /// Initializes a new UniPC multistep scheduler.
    /// </summary>
    /// <param name="config">The noise schedule (beta range and schedule, prediction type, timestep spacing).</param>
    /// <param name="solverOrder">The multistep order (diffusers' <c>solver_order</c>, default 2), 1 to 3.</param>
    /// <param name="useFlowSigmas">
    /// Whether the sampler runs on the rectified-flow path (diffusers' <c>use_flow_sigmas</c>); the model output is then
    /// the flow velocity and <see cref="SchedulerConfig{T}.PredictionType"/> must be
    /// <see cref="DiffusionPredictionType.VPrediction"/>.
    /// </param>
    /// <param name="flowShift">The flow timestep shift (diffusers' <c>flow_shift</c>; Wan 3.0). Default 1.</param>
    /// <exception cref="ArgumentOutOfRangeException">The order is outside 1-3 or the shift is not positive and finite.</exception>
    /// <exception cref="ArgumentException">Flow sigmas with a prediction type other than velocity.</exception>
    public UniPCMultistepScheduler(SchedulerConfig<T> config, int solverOrder = 2, bool useFlowSigmas = false, double flowShift = 1.0)
        : base(config)
    {
        if (solverOrder < 1 || solverOrder > 3)
            throw new ArgumentOutOfRangeException(nameof(solverOrder), solverOrder, "The solver order must be 1, 2 or 3.");
        if (!(flowShift > 0) || double.IsInfinity(flowShift))
            throw new ArgumentOutOfRangeException(nameof(flowShift), flowShift, "The flow shift must be a positive finite number.");
        if (useFlowSigmas && config.PredictionType != DiffusionPredictionType.VPrediction)
            throw new ArgumentException(
                "Flow sigmas need the flow velocity as model output (PredictionType.VPrediction).", nameof(config));

        _solverOrder = solverOrder;
        _useFlowSigmas = useFlowSigmas;
        _flowShift = flowShift;
    }

    /// <inheritdoc />
    [AiDotNet.Attributes.ScalarKernel("N scalar noise levels per SetTimesteps in double precision")]
    public override void SetTimesteps(int inferenceSteps)
    {
        base.SetTimesteps(inferenceSteps);
        int trainSteps = Config.TrainTimesteps;
        int n = inferenceSteps;
        _sigmas = new double[n + 1];

        if (_useFlowSigmas)
        {
            // linspace(1, 1 / T, N + 1)[:-1], shifted; timesteps = sigma * T truncated as diffusers' int64 cast.
            var timesteps = new int[n];
            for (int i = 0; i < n; i++)
            {
                double s = 1.0 - (i * (1.0 - (1.0 / trainSteps)) / n);
                s = _flowShift * s / (1.0 + ((_flowShift - 1.0) * s));
                if (i == 0 && Math.Abs(s - 1.0) < 1e-6) s -= 1e-6;
                _sigmas[i] = s;
                timesteps[i] = Math.Min(trainSteps - 1, Math.Max(0, (int)(s * trainSteps)));
            }
            SetTimestepArray(timesteps);
        }
        else
        {
            var timesteps = Timesteps;
            for (int i = 0; i < n; i++)
            {
                double a = NumOps.ToDouble(AlphasCumulativeProduct[timesteps[i]]);
                _sigmas[i] = Math.Sqrt((1.0 - a) / a);
            }
        }

        _sigmas[n] = 0.0;
        _modelOutputs.Clear();
        _lastSample = null;
        _stepIndex = 0;
        _lowerOrderNums = 0;
        _thisOrder = 1;
    }

    /// <summary>alpha_t and sigma_t of a noise level (diffusers' <c>_sigma_to_alpha_sigma_t</c>).</summary>
    private (double Alpha, double Sigma) AlphaSigma(double sigma)
    {
        if (_useFlowSigmas) return (1.0 - sigma, sigma);
        double alpha = 1.0 / Math.Sqrt((sigma * sigma) + 1.0);
        return (alpha, sigma * alpha);
    }

    private double Lambda(double sigma)
    {
        var (alpha, s) = AlphaSigma(sigma);
        return Math.Log(alpha) - Math.Log(s);
    }

    /// <summary>The data prediction x_0 of the model output (diffusers' <c>convert_model_output</c>, predict_x0).</summary>
    private Vector<T> ToDataPrediction(Vector<T> modelOutput, Vector<T> sample)
    {
        double sigma = _sigmas[_stepIndex];
        var (alpha, sigmaT) = AlphaSigma(sigma);
        Vector<T> x0;
        if (_useFlowSigmas)
        {
            x0 = Engine.Subtract(sample, Engine.Multiply(modelOutput, NumOps.FromDouble(sigma)));
        }
        else
        {
            switch (Config.PredictionType)
            {
                case DiffusionPredictionType.Sample:
                    x0 = modelOutput;
                    break;
                case DiffusionPredictionType.VPrediction:
                    x0 = Engine.Subtract(Engine.Multiply(sample, NumOps.FromDouble(alpha)),
                        Engine.Multiply(modelOutput, NumOps.FromDouble(sigmaT)));
                    break;
                default:
                    x0 = Engine.Multiply(Engine.Subtract(sample, Engine.Multiply(modelOutput, NumOps.FromDouble(sigmaT))),
                        NumOps.FromDouble(1.0 / alpha));
                    break;
            }
        }

        return ClipSampleIfNeeded(x0);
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

        var converted = ToDataPrediction(modelOutput, sample);
        if (_stepIndex > 0 && _lastSample is not null)
            sample = Corrector(converted, _lastSample, sample, _thisOrder);

        _modelOutputs.Add(converted);
        if (_modelOutputs.Count > _solverOrder) _modelOutputs.RemoveAt(0);

        int order = Math.Min(_solverOrder, steps - _stepIndex); // lower_order_final
        _thisOrder = Math.Min(order, _lowerOrderNums + 1);
        _lastSample = sample;
        var prev = Predictor(sample, _thisOrder);
        if (_lowerOrderNums < _solverOrder) _lowerOrderNums++;
        _stepIndex++;
        return prev;
    }

    /// <summary>The coefficients shared by UniP and UniC: h_phi_1, B(h) (bh2) and the b vector.</summary>
    private static (double HPhi1, double Bh, double[] B) Coefficients(double h, int order)
    {
        double hh = -h; // predict_x0
        double hPhi1 = ExpM1(hh);
        double hPhiK = (hPhi1 / hh) - 1.0;
        double bh = ExpM1(hh); // bh2
        var b = new double[order];
        double factorial = 1.0;
        for (int i = 1; i <= order; i++)
        {
            b[i - 1] = hPhiK * factorial / bh;
            factorial *= i + 1;
            hPhiK = (hPhiK / hh) - (1.0 / factorial);
        }
        return (hPhi1, bh, b);
    }

    [AiDotNet.Attributes.ScalarKernel("per history term (at most solverOrder) scalar coefficients; the sample math is engine ops")]
    private Vector<T> Predictor(Vector<T> x, int order)
    {
        double sigmaT = _sigmas[_stepIndex + 1], sigmaS0 = _sigmas[_stepIndex];
        var (alphaT, sT) = AlphaSigma(sigmaT);
        var (_, sS0) = AlphaSigma(sigmaS0);
        double lambdaS0 = Lambda(sigmaS0);
        double h = Lambda(sigmaT) - lambdaS0;
        var m0 = _modelOutputs[_modelOutputs.Count - 1];

        var rks = new double[order];
        var d1s = new List<Vector<T>>();
        for (int i = 1; i < order; i++)
        {
            double rk = (Lambda(_sigmas[_stepIndex - i]) - lambdaS0) / h;
            rks[i - 1] = rk;
            d1s.Add(Engine.Multiply(Engine.Subtract(_modelOutputs[_modelOutputs.Count - 1 - i], m0), NumOps.FromDouble(1.0 / rk)));
        }
        rks[order - 1] = 1.0;
        var (hPhi1, bh, b) = Coefficients(h, order);

        var xt = Engine.Subtract(Engine.Multiply(x, NumOps.FromDouble(sT / sS0)), Engine.Multiply(m0, NumOps.FromDouble(alphaT * hPhi1)));
        if (d1s.Count > 0)
        {
            // Order 2 uses rho = 1/2 (diffusers' simplified UniP-2); higher orders solve R[:-1, :-1] rho = b[:-1].
            double[] rhos = order == 2 ? new[] { 0.5 } : Solve(Vandermonde(rks, order - 1), b.Take(order - 1).ToArray());
            var residual = WeightedSum(rhos, d1s);
            xt = Engine.Subtract(xt, Engine.Multiply(residual, NumOps.FromDouble(alphaT * bh)));
        }
        return xt;
    }

    [AiDotNet.Attributes.ScalarKernel("per history term (at most solverOrder) scalar coefficients; the sample math is engine ops")]
    private Vector<T> Corrector(Vector<T> modelT, Vector<T> lastSample, Vector<T> thisSample, int order)
    {
        _ = thisSample;
        double sigmaT = _sigmas[_stepIndex], sigmaS0 = _sigmas[_stepIndex - 1];
        var (alphaT, sT) = AlphaSigma(sigmaT);
        var (_, sS0) = AlphaSigma(sigmaS0);
        double lambdaS0 = Lambda(sigmaS0);
        double h = Lambda(sigmaT) - lambdaS0;
        var m0 = _modelOutputs[_modelOutputs.Count - 1];

        var rks = new double[order];
        var d1s = new List<Vector<T>>();
        for (int i = 1; i < order; i++)
        {
            double rk = (Lambda(_sigmas[_stepIndex - (i + 1)]) - lambdaS0) / h;
            rks[i - 1] = rk;
            d1s.Add(Engine.Multiply(Engine.Subtract(_modelOutputs[_modelOutputs.Count - 1 - i], m0), NumOps.FromDouble(1.0 / rk)));
        }
        rks[order - 1] = 1.0;
        var (hPhi1, bh, b) = Coefficients(h, order);
        double[] rhos = order == 1 ? new[] { 0.5 } : Solve(Vandermonde(rks, order), b);

        var xt = Engine.Subtract(Engine.Multiply(lastSample, NumOps.FromDouble(sT / sS0)), Engine.Multiply(m0, NumOps.FromDouble(alphaT * hPhi1)));
        var correction = Engine.Multiply(Engine.Subtract(modelT, m0), NumOps.FromDouble(rhos[rhos.Length - 1]));
        if (d1s.Count > 0)
            correction = Engine.Add(correction, WeightedSum(rhos.Take(rhos.Length - 1).ToArray(), d1s));
        return Engine.Subtract(xt, Engine.Multiply(correction, NumOps.FromDouble(alphaT * bh)));
    }

    [AiDotNet.Attributes.ScalarKernel("one scalar weight per history term; the sums are engine ops")]
    private Vector<T> WeightedSum(double[] weights, List<Vector<T>> terms)
    {
        var sum = Engine.Multiply(terms[0], NumOps.FromDouble(weights[0]));
        for (int i = 1; i < terms.Count; i++)
            sum = Engine.Add(sum, Engine.Multiply(terms[i], NumOps.FromDouble(weights[i])));
        return sum;
    }

    /// <summary>R[i, j] = rks[j]^i for i, j &lt; size (diffusers stacks torch.pow(rks, i - 1)).</summary>
    private static double[,] Vandermonde(double[] rks, int size)
    {
        var r = new double[size, size];
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                r[i, j] = Math.Pow(rks[j], i);
        return r;
    }

    /// <summary>Solves the small dense system a x = b by Gaussian elimination with partial pivoting.</summary>
    private static double[] Solve(double[,] a, double[] b)
    {
        int n = b.Length;
        var m = (double[,])a.Clone();
        var x = (double[])b.Clone();
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            for (int row = col + 1; row < n; row++)
                if (Math.Abs(m[row, col]) > Math.Abs(m[pivot, col])) pivot = row;
            if (pivot != col)
            {
                for (int k = 0; k < n; k++) (m[col, k], m[pivot, k]) = (m[pivot, k], m[col, k]);
                (x[col], x[pivot]) = (x[pivot], x[col]);
            }
            for (int row = col + 1; row < n; row++)
            {
                double f = m[row, col] / m[col, col];
                for (int k = col; k < n; k++) m[row, k] -= f * m[col, k];
                x[row] -= f * x[col];
            }
        }
        for (int row = n - 1; row >= 0; row--)
        {
            double s = x[row];
            for (int k = row + 1; k < n; k++) s -= m[row, k] * x[k];
            x[row] = s / m[row, row];
        }
        return x;
    }

    /// <summary>e^x - 1 without cancellation for small x.</summary>
    private static double ExpM1(double x)
        => Math.Abs(x) < 1e-5 ? x + (x * x / 2.0) + (x * x * x / 6.0) : Math.Exp(x) - 1.0;

    /// <summary>The flow noise level of <paramref name="timestep"/>: its inference sigma when on the grid, else t / T.</summary>
    private double FlowSigma(int timestep)
    {
        int index = Array.IndexOf(Timesteps, timestep);
        return index >= 0 && index < _sigmas.Length - 1 ? _sigmas[index] : (double)timestep / Config.TrainTimesteps;
    }

    /// <inheritdoc />
    /// <remarks>On the flow path x = (1 - sigma) x_0 + sigma noise; otherwise the VP forward process.</remarks>
    public override Vector<T> AddNoise(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        if (!_useFlowSigmas) return base.AddNoise(originalSample, noise, timestep);
        if (originalSample is null) throw new ArgumentNullException(nameof(originalSample));
        if (noise is null) throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));
        if (timestep < 0 || timestep >= Config.TrainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep));
        double sigma = FlowSigma(timestep);
        return Engine.Add(Engine.Multiply(originalSample, NumOps.FromDouble(1.0 - sigma)), Engine.Multiply(noise, NumOps.FromDouble(sigma)));
    }

    /// <inheritdoc />
    /// <remarks>
    /// The flow velocity noise - x_0 on the flow path; otherwise epsilon, v = sqrt(a) noise - sqrt(1 - a) x_0, or x_0
    /// for the configured prediction type.
    /// </remarks>
    public Vector<T> GetTrainingTarget(Vector<T> originalSample, Vector<T> noise, int timestep)
    {
        if (originalSample is null) throw new ArgumentNullException(nameof(originalSample));
        if (noise is null) throw new ArgumentNullException(nameof(noise));
        if (originalSample.Length != noise.Length)
            throw new ArgumentException("Original sample and noise must have the same length.", nameof(noise));
        if (_useFlowSigmas) return Engine.Subtract(noise, originalSample);
        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                return originalSample;
            case DiffusionPredictionType.VPrediction:
            {
                if (timestep < 0 || timestep >= Config.TrainTimesteps)
                    throw new ArgumentOutOfRangeException(nameof(timestep));
                T a = AlphasCumulativeProduct[timestep];
                return Engine.Subtract(Engine.Multiply(noise, NumOps.Sqrt(a)),
                    Engine.Multiply(originalSample, NumOps.Sqrt(NumOps.Subtract(NumOps.One, a))));
            }
            default:
                return noise;
        }
    }

    /// <inheritdoc />
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["scheduler_type"] = "UniPCMultistep";
        state["solver_order"] = _solverOrder;
        state["solver_type"] = "bh2";
        state["use_flow_sigmas"] = _useFlowSigmas;
        state["flow_shift"] = _flowShift;
        state["step_index"] = _stepIndex;
        return state;
    }
}
