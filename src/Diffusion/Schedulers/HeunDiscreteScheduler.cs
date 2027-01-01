using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Heun discrete scheduler for diffusion model sampling using second-order Heun's method.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Heun scheduler implements second-order ODE solving for diffusion sampling.
/// It performs two model evaluations per step (predictor + corrector) to achieve
/// higher accuracy than first-order methods like Euler.
/// </para>
/// <para>
/// <b>For Beginners:</b> Heun's method is like Euler but smarter:
///
/// 1. Euler takes one step and hopes for the best
/// 2. Heun takes a trial step, evaluates the derivative there too,
///    then averages both derivatives for a more accurate step
///
/// Key characteristics:
/// - Second-order accuracy (better than Euler per step)
/// - Two model evaluations per step (so 20 Heun steps = 40 model calls)
/// - Good quality with fewer steps than Euler
/// - Deterministic: same seed always produces the same result
///
/// When to use Heun:
/// - When you want higher quality per step than Euler
/// - When model evaluation cost is acceptable
/// - When you want smooth, accurate trajectories
/// </para>
/// <para>
/// <b>Reference:</b> Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models", NeurIPS 2022
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class HeunDiscreteScheduler<T> : NoiseSchedulerBase<T>, INoiseSchedulerInputScaling<T>
{
    /// <summary>
    /// Sigma values aligned with <see cref="NoiseSchedulerBase{T}.Timesteps"/>, as diffusers lays them out:
    /// [s0, s1, s1, s2, s2, ..., s_{N-1}, s_{N-1}, 0].
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _sigmas;

    // State carried from a predictor (first-order) call to the corrector call that follows it.
    private Vector<T>? _prevDerivative;
    private Vector<T>? _prevSample;
    private T _prevDt;

    // Index of the next expected entry of Timesteps (diffusers' step_index).
    private int _stepIndex;

    /// <summary>
    /// Initializes a new instance of the Heun discrete scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler including beta schedule parameters.</param>
    public HeunDiscreteScheduler(SchedulerConfig<T> config) : base(config)
    {
        _prevDt = NumOps.Zero;
    }

    /// <summary>
    /// Sets up the inference timesteps and computes the sigma schedule.
    /// </summary>
    /// <param name="inferenceSteps">Number of denoising steps (each but the last takes two model evaluations).</param>
    /// <remarks>
    /// As in diffusers' <c>HeunDiscreteScheduler</c>, every timestep after the first is listed twice,
    /// [t0, t1, t1, t2, t2, ...], so <see cref="NoiseSchedulerBase{T}.Timesteps"/> has 2N - 1 entries. A sampling
    /// loop calls the model and <see cref="Step"/> once per entry: the first of a pair is the corrector of the previous
    /// step (its model call is conditioned on the next timestep, where the intermediate sample lives) and the second
    /// is the predictor of the next step.
    /// </remarks>
    public override void SetTimesteps(int inferenceSteps)
    {
        base.SetTimesteps(inferenceSteps);
        var grid = Timesteps;
        int n = grid.Length;
        var timesteps = new int[Math.Max(0, 2 * n - 1)];
        if (n > 0)
        {
            timesteps[0] = grid[0];
            for (int i = 1; i < n; i++)
            {
                timesteps[2 * i - 1] = grid[i];
                timesteps[2 * i] = grid[i];
            }
        }

        SetTimestepArray(timesteps);
        RestoreScheduleFromTimesteps();
    }

    /// <inheritdoc />
    private protected override void RestoreScheduleFromTimesteps()
    {
        // One sigma per timestep-list entry followed by the terminal 0: [s0, s1, s1, ..., s_{N-1}, s_{N-1}, 0].
        _sigmas = SchedulerTensorOps.KarrasSigmas(AlphasCumulativeProduct, Timesteps);
        ResetState();
    }

    /// <inheritdoc />
    /// <remarks>The sample lives in k-diffusion sigma space, so unit Gaussian noise is scaled to sigma_max.</remarks>
    public T InitialNoiseSigma => SchedulerTensorOps.SigmaSpaceInitialNoiseSigma(_sigmas, Config.TimestepSpacing);

    /// <inheritdoc />
    /// <remarks>Returns sample / sqrt(sigma_t^2 + 1), the variance-preserving input the denoiser was trained on.</remarks>
    public Tensor<T> ScaleModelInput(Tensor<T> sample, int timestep)
        => SchedulerTensorOps.ScaleSigmaSpaceModelInput(sample, _sigmas, timestep, TrainTimesteps, SigmaIndex);

    private void ResetState()
    {
        _prevDerivative = null;
        _prevSample = null;
        _prevDt = NumOps.Zero;
        _stepIndex = 0;
    }

    /// <summary>
    /// Performs one Heun call: a predictor (Euler) step or the corrector that completes it.
    /// </summary>
    /// <param name="modelOutput">The model's output for <paramref name="sample"/> at <paramref name="timestep"/>.</param>
    /// <param name="timestep">The current entry of <see cref="NoiseSchedulerBase{T}.Timesteps"/>.</param>
    /// <param name="sample">The current sigma-space sample.</param>
    /// <param name="eta">Not used in deterministic Heun. Included for interface compatibility.</param>
    /// <param name="noise">Not used in deterministic Heun. Included for interface compatibility.</param>
    /// <returns>The sample for the next entry of the timestep list.</returns>
    /// <remarks>
    /// <para>
    /// Call once per entry of <see cref="NoiseSchedulerBase{T}.Timesteps"/>, in order, exactly like any other
    /// scheduler (diffusers semantics):
    /// </para>
    /// <para>
    /// Predictor (first-order) call at sigma_i: d1 = (x - x0) / sigma_i, returns x + d1 (sigma_{i+1} - sigma_i).
    /// Corrector call, whose model output was evaluated at the intermediate sample and the next timestep:
    /// d2 = (x' - x0') / sigma_{i+1}, returns x + (d1 + d2) / 2 (sigma_{i+1} - sigma_i) from the predictor's sample.
    /// </para>
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        var sigmas = _sigmas
            ?? throw new InvalidOperationException("Sigmas not initialized. Call SetTimesteps() before Step().");

        int index = ResolveStepIndex(timestep);
        _stepIndex = index + 1;

        // Odd entries are the corrector half of a pair (diffusers' state_in_first_order == False).
        bool corrector = index % 2 == 1 && _prevDerivative is not null && _prevSample is not null;
        if (!corrector)
            return HeunPredictorStep(modelOutput, timestep, sample, sigmas[index], sigmas[index + 1]);

        return HeunCorrectorStep(modelOutput, timestep, sample, sigmas[index]);
    }

    /// <summary>
    /// First-order call: compute derivative d1, take the Euler step, store state for the corrector.
    /// </summary>
    private Vector<T> HeunPredictorStep(Vector<T> modelOutput, int timestep, Vector<T> sample, T sigma, T sigmaNext)
    {
        T dt = NumOps.Subtract(sigmaNext, sigma);
        bool isLast = NumOps.Equals(sigmaNext, NumOps.Zero);

        Vector<T> d1;
        if (!Config.ClipSample && SchedulerTensorOps.CanUseFusedLinearCombine<T>())
        {
            switch (Config.PredictionType)
            {
                case DiffusionPredictionType.Sample:
                {
                    T invSigma = NumOps.Divide(NumOps.One, sigma);
                    d1 = SchedulerTensorOps.LinearCombine2(sample, invSigma, modelOutput, NumOps.Negate(invSigma));
                    break;
                }
                case DiffusionPredictionType.VPrediction:
                {
                    T sigmaSqPlusOne = NumOps.Add(NumOps.Multiply(sigma, sigma), NumOps.One);
                    d1 = SchedulerTensorOps.LinearCombine2(
                        sample, NumOps.Divide(sigma, sigmaSqPlusOne),
                        modelOutput, NumOps.Divide(NumOps.One, NumOps.Sqrt(sigmaSqPlusOne)));
                    break;
                }
                default: // Epsilon: d1 = (sample - (sample - sigma * eps)) / sigma = eps
                    d1 = modelOutput;
                    break;
            }
        }
        else
        {
            Vector<T> predOriginal = ConvertToPredOriginal(modelOutput, sample, sigma, timestep);
            predOriginal = ClipSampleIfNeeded(predOriginal);

            // d1 = (x_t - pred_x_0) / sigma_t
            d1 = Engine.Divide(Engine.Subtract(sample, predOriginal), sigma);
        }

        if (isLast)
        {
            // The last step goes to sigma = 0 with plain Euler (there is no corrector entry after it).
            _prevDerivative = null;
            _prevSample = null;
        }
        else
        {
            _prevDerivative = d1;
            _prevSample = sample;
            _prevDt = dt;
        }

        return SchedulerTensorOps.LinearCombine2(sample, NumOps.One, d1, dt);
    }

    /// <summary>
    /// Second-order call: the model output was evaluated at the intermediate sample (sigma_next) and the next
    /// timestep; average the two derivatives and redo the step from the predictor's sample.
    /// </summary>
    private Vector<T> HeunCorrectorStep(Vector<T> modelOutput, int timestep, Vector<T> sampleIntermediate, T sigmaNext)
    {
        var d1 = _prevDerivative ?? throw new InvalidOperationException("Heun corrector called without a predictor.");
        var originalSample = _prevSample ?? throw new InvalidOperationException("Heun corrector called without a predictor.");
        T dt = _prevDt;

        _prevDerivative = null;
        _prevSample = null;

        T halfDt = NumOps.Multiply(NumOps.FromDouble(0.5), dt);
        if (!Config.ClipSample && SchedulerTensorOps.CanUseFusedLinearCombine<T>())
        {
            switch (Config.PredictionType)
            {
                case DiffusionPredictionType.Sample:
                {
                    T cInterm = NumOps.Divide(halfDt, sigmaNext);
                    return SchedulerTensorOps.LinearCombine4(
                        originalSample, NumOps.One,
                        d1, halfDt,
                        sampleIntermediate, cInterm,
                        modelOutput, NumOps.Negate(cInterm));
                }
                case DiffusionPredictionType.VPrediction:
                {
                    T sigmaSqPlusOne = NumOps.Add(NumOps.Multiply(sigmaNext, sigmaNext), NumOps.One);
                    T cInterm = NumOps.Divide(NumOps.Multiply(halfDt, sigmaNext), sigmaSqPlusOne);
                    T cModel = NumOps.Divide(halfDt, NumOps.Sqrt(sigmaSqPlusOne));
                    return SchedulerTensorOps.LinearCombine4(
                        originalSample, NumOps.One,
                        d1, halfDt,
                        sampleIntermediate, cInterm,
                        modelOutput, cModel);
                }
                default: // Epsilon: d2 = modelOutput
                    return SchedulerTensorOps.LinearCombine3(
                        originalSample, NumOps.One,
                        d1, halfDt,
                        modelOutput, halfDt);
            }
        }

        Vector<T> predOriginal2 = ConvertToPredOriginal(modelOutput, sampleIntermediate, sigmaNext, timestep);
        predOriginal2 = ClipSampleIfNeeded(predOriginal2);

        // d2 = (x_intermediate - pred_x0_2) / sigma_next
        var d2 = Engine.Divide(Engine.Subtract(sampleIntermediate, predOriginal2), sigmaNext);

        return SchedulerTensorOps.LinearCombine3(originalSample, NumOps.One, d1, halfDt, d2, halfDt);
    }

    /// <summary>
    /// The index of <paramref name="timestep"/> in the timestep list: the expected next entry when it matches, else
    /// the last entry with that value (the predictor of a repeated pair, as diffusers starts mid-schedule), else the
    /// nearest entry.
    /// </summary>
    private int ResolveStepIndex(int timestep)
    {
        var timesteps = Timesteps;
        if (timesteps.Length == 0)
            throw new InvalidOperationException("Call SetTimesteps() before Step().");
        if (_stepIndex < timesteps.Length && timesteps[_stepIndex] == timestep)
            return _stepIndex;

        int closestIdx = 0;
        int closestDist = int.MaxValue;
        for (int i = 0; i < timesteps.Length; i++)
        {
            int dist = Math.Abs(timesteps[i] - timestep);
            if (dist <= closestDist)
            {
                closestDist = dist;
                closestIdx = i;
            }
        }

        return closestIdx;
    }

    /// <summary>
    /// The index into the sigma table of <paramref name="timestep"/>; both entries of a repeated pair share a sigma.
    /// </summary>
    private int SigmaIndex(int timestep)
    {
        var timesteps = Timesteps;
        int closestIdx = 0;
        int closestDist = int.MaxValue;
        for (int i = 0; i < timesteps.Length; i++)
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
    /// Converts model output to predicted original sample based on prediction type.
    /// </summary>
    internal Vector<T> ConvertToPredOriginal(Vector<T> modelOutput, Vector<T> sample, T sigma, int timestep)
    {
        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                return modelOutput;

            case DiffusionPredictionType.VPrediction:
                // The sample lives in sigma space (x_t / sqrt(alpha_cumprod)), so as in diffusers
                // x0 = sample / (sigma^2 + 1) - v * sigma / sqrt(sigma^2 + 1), formed without sigma^2.
                return SchedulerTensorOps.SigmaSpaceVPredictionToSample(modelOutput, sample, sigma);

            default: // Epsilon
                var scaledNoise = Engine.Multiply(modelOutput, sigma);
                return Engine.Subtract(sample, scaledNoise);
        }
    }

    /// <summary>
    /// Creates a Heun scheduler with default Stable Diffusion settings.
    /// </summary>
    public static HeunDiscreteScheduler<T> CreateDefault()
    {
        return new HeunDiscreteScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion());
    }
}
