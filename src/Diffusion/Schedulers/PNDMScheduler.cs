using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// PNDM (Pseudo Numerical Methods for Diffusion Models) scheduler implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PNDM uses pseudo numerical methods to accelerate diffusion sampling. It can achieve
/// high-quality results with even fewer steps than DDIM by using a combination of
/// linear multi-step methods and improved transfer techniques.
/// </para>
/// <para>
/// <b>For Beginners:</b> PNDM is an advanced method for fast image generation.
///
/// Think of diffusion like walking down a mountain (from noise to clean image):
/// - DDPM: Take 1000 tiny careful steps
/// - DDIM: Take 50 medium steps
/// - PNDM: Take 20 smart steps using "momentum" from previous steps
///
/// The key insight is that PNDM remembers its previous predictions and uses them
/// to make better guesses about where to step next. It's like a ball rolling down
/// a hill - it uses its momentum to move faster.
///
/// Advantages:
/// - Very fast generation (often 20-25 steps for good quality)
/// - Uses multi-step methods from numerical analysis
/// - Good balance of speed and quality
///
/// The scheduler operates in two phases:
/// 1. A second-order warm-up (the repeated second timestep) while the history fills
/// 2. Plms (Pseudo Linear Multi-Step) for the remaining steps (diffusers skip_prk_steps=True)
/// </para>
/// <para>
/// <b>Reference:</b> "Pseudo Numerical Methods for Diffusion Models on Manifolds" by Liu et al., 2022
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class PNDMScheduler<T> : NoiseSchedulerBase<T>
{
    /// <summary>
    /// History of model outputs for multi-step methods (the last four, as diffusers' <c>ets</c>).
    /// </summary>
    private readonly List<Vector<T>> _ets = new();

    /// <summary>
    /// Number of <see cref="Step"/> calls since <see cref="SetTimesteps"/> (diffusers' <c>counter</c>).
    /// </summary>
    private int _counter;

    /// <summary>
    /// The sample at the first timestep, which the warm-up step (the second call) restarts from.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private Vector<T>? _currentSample;

    /// <summary>
    /// The distinct inference timesteps, highest first (<see cref="NoiseSchedulerBase{T}.Timesteps"/> repeats
    /// the second one for the warm-up step).
    /// </summary>
    private int[] _grid = Array.Empty<int>();

    /// <summary>
    /// Initializes a new instance of the PNDM scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler including beta schedule parameters.</param>
    /// <exception cref="ArgumentNullException">Thrown when config is null.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a PNDM scheduler for fast, high-quality generation.
    /// PNDM works best with 20-50 inference steps.
    /// </para>
    /// <example>
    /// <code>
    /// // Create PNDM scheduler with default settings
    /// var config = SchedulerConfig&lt;double&gt;.CreateDefault();
    /// var scheduler = new PNDMScheduler&lt;double&gt;(config);
    ///
    /// // Set up for 25 inference steps (PNDM works well with few steps)
    /// scheduler.SetTimesteps(25);
    /// </code>
    /// </example>
    /// </remarks>
    public PNDMScheduler(SchedulerConfig<T> config) : base(config)
    {
        _counter = 0;
    }

    /// <summary>
    /// Sets up the inference timesteps and resets the scheduler state.
    /// </summary>
    /// <param name="inferenceSteps">Number of denoising steps to use during inference.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when inferenceSteps is invalid.</exception>
    /// <remarks>
    /// As diffusers' <c>PNDMScheduler(skip_prk_steps=True)</c>, <see cref="NoiseSchedulerBase{T}.Timesteps"/>
    /// is the trailing grid with its second entry repeated (999, 899, 899, 799, ... for 10 steps): the repeated
    /// call is the second-order warm-up step, so a sampler that calls <see cref="Step"/> once per entry runs
    /// the full PLMS method. Its length is therefore <paramref name="inferenceSteps"/> + 1 for two or more steps.
    /// </remarks>
    public override void SetTimesteps(int inferenceSteps)
    {
        base.SetTimesteps(inferenceSteps);
        _grid = Timesteps.ToArray();
        if (_grid.Length >= 2)
        {
            var plms = new int[_grid.Length + 1];
            plms[0] = _grid[0];
            Array.Copy(_grid, 1, plms, 1, 1);
            Array.Copy(_grid, 1, plms, 2, _grid.Length - 1);
            SetTimestepArray(plms);
        }

        ResetState();
    }

    /// <summary>
    /// Resets the scheduler state for a new generation run.
    /// </summary>
    private void ResetState()
    {
        _ets.Clear();
        _counter = 0;
        _currentSample = null;
    }

    /// <summary>
    /// Performs one PNDM (PLMS) denoising step.
    /// </summary>
    /// <param name="modelOutput">The model output, interpreted according to <see cref="SchedulerConfig{T}.PredictionType"/>.</param>
    /// <param name="timestep">The current timestep in the diffusion process.</param>
    /// <param name="sample">The current noisy sample.</param>
    /// <param name="eta">Not used in PNDM (deterministic scheduler). Included for interface compatibility.</param>
    /// <param name="noise">Not used in PNDM. Included for interface compatibility.</param>
    /// <returns>The sample at the next timestep.</returns>
    /// <exception cref="ArgumentNullException">Thrown when modelOutput or sample is null.</exception>
    /// <exception cref="ArgumentException">Thrown when modelOutput and sample have different lengths.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when timestep is out of range.</exception>
    /// <remarks>
    /// <para>
    /// This is diffusers' <c>step_plms</c> (the <c>skip_prk_steps=True</c> mode): the first call takes an
    /// Euler step from the first timestep and stores the sample; the second call (at the repeated timestep)
    /// averages the two model outputs and redoes the first step from the stored sample (a second-order
    /// warm-up); later calls use the 2-, 3- and 4-step Adams-Bashforth combinations of the stored outputs.
    /// Each combined output is turned into x_0 and epsilon at the timestep it belongs to, and the sample moves
    /// to the next distinct timestep with the DDIM transfer (the clean end after the last one).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method intelligently combines current and past
    /// predictions to take larger, more accurate steps. It's like using a running
    /// average to smooth out predictions and make faster progress.
    /// </para>
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        // Ensure SetTimesteps was called before Step
        if (Timesteps.Length == 0)
            throw new InvalidOperationException("Timesteps not initialized. Call SetTimesteps() before Step().");

        int fromTimestep = timestep;
        int toTimestep = NextGridTimestep(timestep);
        Vector<T> combined;

        if (_counter != 1)
        {
            while (_ets.Count > 3)
                _ets.RemoveAt(0);
            _ets.Add(CopyVector(modelOutput));
        }
        else
        {
            // Warm-up correction: redo the first step, from the first timestep to this one.
            toTimestep = timestep;
            fromTimestep = PreviousGridTimestep(timestep);
        }

        if (_ets.Count == 1 && _counter == 0)
        {
            combined = modelOutput;
            _currentSample = CopyVector(sample);
        }
        else if (_ets.Count == 1 && _counter == 1)
        {
            combined = Engine.Multiply(Engine.Add(modelOutput, _ets[^1]), NumOps.FromDouble(0.5));
            sample = _currentSample ?? throw new InvalidOperationException("PNDM warm-up sample not initialized.");
            _currentSample = null;
        }
        else
        {
            combined = ComputeLinearMultiStep();
        }

        T alphaCumprodPrev = toTimestep >= 0 ? AlphasCumulativeProduct[toTimestep] : AlphasCumulativeProduct[0];
        var (predOriginal, predEpsilon) = PredictOriginalAndEpsilon(combined, fromTimestep, sample);
        var result = ComputePrevSample(predOriginal, predEpsilon, alphaCumprodPrev);

        _counter++;
        return result;
    }

    /// <summary>
    /// The distinct grid timestep after <paramref name="timestep"/>, or -1 after the last one.
    /// </summary>
    private int NextGridTimestep(int timestep)
    {
        int index = Array.IndexOf(_grid, timestep);
        if (index >= 0)
            return index + 1 < _grid.Length ? _grid[index + 1] : -1;

        int previous = timestep - Config.TrainTimesteps / Math.Max(1, _grid.Length);
        return previous < 0 ? -1 : previous;
    }

    /// <summary>
    /// The distinct grid timestep before (noisier than) <paramref name="timestep"/>.
    /// </summary>
    private int PreviousGridTimestep(int timestep)
    {
        int index = Array.IndexOf(_grid, timestep);
        if (index > 0)
            return _grid[index - 1];

        return Math.Min(Config.TrainTimesteps - 1, timestep + Config.TrainTimesteps / Math.Max(1, _grid.Length));
    }

    /// <summary>
    /// Computes the linear multi-step combination of the stored model outputs (VECTORIZED).
    /// </summary>
    private Vector<T> ComputeLinearMultiStep()
    {
        switch (_ets.Count)
        {
            case 1:
                return CopyVector(_ets[0]);

            case 2:
                // (3 * e_{t-1} - e_{t-2}) / 2
                var scaled1 = Engine.Multiply(_ets[1], NumOps.FromDouble(3.0));
                return Engine.Multiply(Engine.Subtract(scaled1, _ets[0]), NumOps.FromDouble(0.5));

            case 3:
                // (23 * e_{t-1} - 16 * e_{t-2} + 5 * e_{t-3}) / 12
                var term1 = Engine.Multiply(_ets[2], NumOps.FromDouble(23.0 / 12.0));
                var term2 = Engine.Multiply(_ets[1], NumOps.FromDouble(-16.0 / 12.0));
                var term3 = Engine.Multiply(_ets[0], NumOps.FromDouble(5.0 / 12.0));
                return Engine.Add(Engine.Add(term1, term2), term3);

            default:
                // (55 * e_{t-1} - 59 * e_{t-2} + 37 * e_{t-3} - 9 * e_{t-4}) / 24
                var t1 = Engine.Multiply(_ets[3], NumOps.FromDouble(55.0 / 24.0));
                var t2 = Engine.Multiply(_ets[2], NumOps.FromDouble(-59.0 / 24.0));
                var t3 = Engine.Multiply(_ets[1], NumOps.FromDouble(37.0 / 24.0));
                var t4 = Engine.Multiply(_ets[0], NumOps.FromDouble(-9.0 / 24.0));
                return Engine.Add(Engine.Add(t1, t2), Engine.Add(t3, t4));
        }
    }

    /// <summary>
    /// Computes the previous sample from the predicted original and epsilon (VECTORIZED):
    /// x_prev = sqrt(alpha_prev) * x_0 + sqrt(1 - alpha_prev) * eps.
    /// </summary>
    private Vector<T> ComputePrevSample(Vector<T> predOriginal, Vector<T> epsilon, T alphaCumprodPrev)
    {
        T sqrtAlphaCumprodPrev = NumOps.Sqrt(alphaCumprodPrev);
        T sqrtOneMinusAlphaCumprodPrev = NumOps.Sqrt(NumOps.Subtract(NumOps.One, alphaCumprodPrev));

        var originalTerm = Engine.Multiply(predOriginal, sqrtAlphaCumprodPrev);
        var noiseTerm = Engine.Multiply(epsilon, sqrtOneMinusAlphaCumprodPrev);
        return Engine.Add(originalTerm, noiseTerm);
    }

    /// <summary>
    /// Creates a copy of a vector.
    /// </summary>
    private static Vector<T> CopyVector(Vector<T> source)
    {
        return source.Clone();
    }

    /// <inheritdoc />
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["counter"] = _counter;
        state["ets_count"] = _ets.Count;
        return state;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Note: The counter is not restored because the model output history (_ets) cannot be
    /// serialized without significant overhead. Restoring counter without history would cause
    /// incorrect behavior in PLMS mode which relies on previous outputs.
    /// After loading state, the scheduler will restart from the warm-up step.
    /// </remarks>
    public override void LoadState(Dictionary<string, object> state)
    {
        base.LoadState(state);
        _grid = Timesteps.Distinct().ToArray();
        ResetState();
        // Counter is intentionally not restored - see remarks above
    }
}
