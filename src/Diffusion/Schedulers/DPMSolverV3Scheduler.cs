using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// DPM-Solver v3 scheduler with empirical model statistics for improved convergence.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DPM-Solver v3 improves upon v2 by incorporating empirical statistics (mean and variance)
/// of the model output at each timestep. These statistics are used to better estimate the
/// true ODE solution, reducing both truncation and discretization errors.
/// </para>
/// <para>
/// <b>For Beginners:</b> DPM-Solver v3 is a smarter version of DPM-Solver that learns from
/// how the model typically behaves at each step. By understanding the model's patterns,
/// it can take better shortcuts, reaching high quality in even fewer steps.
/// </para>
/// <para>
/// Reference: Zheng et al., "DPM-Solver-v3: Improved Diffusion ODE Solver with Empirical Model Statistics", NeurIPS 2023
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class DPMSolverV3Scheduler<T> : NoiseSchedulerBase<T>
{
    // Without the empirical model statistics (EMS) of the denoiser, DPM-Solver-v3's predictor reduces to the
    // DPM-Solver++ multistep data-prediction update on the variance-preserving path (Zheng et al. 2023, Sec. 3.2:
    // l = 1, s = 0, b = 0). This scheduler has no EMS to load, so it is that solver.
    private readonly DPMSolverMultistepScheduler<T> _solver;
    private readonly int _solverOrder;

    /// <inheritdoc />
    /// <remarks>
    /// The wrapped <see cref="DPMSolverMultistepScheduler{T}"/> spaces its linspace / leading grids over N + 1 points,
    /// so the grid this scheduler exposes must too: each update lands on the solver's next timestep, and the caller
    /// evaluates the model there.
    /// </remarks>
    private protected override bool SpacesOverExtraStep => true;

    /// <summary>
    /// Initializes a new instance of the DPM-Solver-v3 scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler.</param>
    /// <param name="solverOrder">The multistep order, clamped to 1..3. Default: 3 (the paper's order).</param>
    public DPMSolverV3Scheduler(SchedulerConfig<T> config, int solverOrder = 3) : base(config)
    {
        _solverOrder = Math.Max(1, Math.Min(solverOrder, 3));
        _solver = new DPMSolverMultistepScheduler<T>(config, _solverOrder);
    }

    /// <inheritdoc />
    public override void SetTimesteps(int inferenceSteps)
    {
        base.SetTimesteps(inferenceSteps);
        _solver.SetTimesteps(inferenceSteps);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The sample is the variance-preserving x_t = sqrt(alpha_cumprod) x0 + sqrt(1 - alpha_cumprod) eps, and the model
    /// output is interpreted by <see cref="SchedulerConfig{T}.PredictionType"/>, as in diffusers'
    /// <c>DPMSolverMultistepScheduler(algorithm_type="dpmsolver++")</c>.
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);
        return _solver.Step(modelOutput, timestep, sample, eta, noise);
    }

    /// <inheritdoc />
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["solver_order"] = _solverOrder;
        return state;
    }

    /// <inheritdoc />
    public override void LoadState(Dictionary<string, object> state)
    {
        base.LoadState(state);
        if (Timesteps.Length > 0)
            _solver.SetTimesteps(Timesteps.Length);
    }
}
