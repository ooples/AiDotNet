using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Discretized Rectified Flow scheduler with optimized timestep selection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Uses a learned or heuristic discretization of the continuous rectified flow ODE
/// that minimizes truncation error. Timesteps are selected to minimize the difference
/// between discrete and continuous ODE solutions.
/// </para>
/// <para>
/// <b>For Beginners:</b> This scheduler picks the best timesteps to use when converting
/// the continuous flow path into discrete steps. By choosing timesteps more carefully,
/// it gets better results with fewer steps compared to uniform spacing.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class DiscretizedRFScheduler<T> : NoiseSchedulerBase<T>
{
    public DiscretizedRFScheduler(SchedulerConfig<T> config) : base(config) { }

    /// <inheritdoc />
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        // Euler step of dx/dt = v over the gap to the next scheduled flow time (t = timestep / (N - 1)), as the
        // other flow schedulers take it; a fixed 1/N step leaves the trailing grid's intermediate samples off the flow.
        double dt = SchedulerTensorOps.FlowStepSize(Timesteps, timestep, TrainTimesteps, 1.0 / Math.Max(1, Timesteps.Length));
        var dtT = NumOps.FromDouble(dt);

        return Engine.Subtract(sample, Engine.Multiply(modelOutput, dtT));
    }
}
