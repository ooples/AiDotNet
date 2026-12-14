namespace AiDotNet.Interfaces;

/// <summary>
/// Optional scheduler capability that defines the regression target of the denoising training loss when it is not
/// the variance-preserving default, such as for flow-matching schedulers whose <c>AddNoise</c> interpolates linearly.
/// </summary>
/// <typeparam name="T">The numeric element type.</typeparam>
/// <remarks>
/// Without this capability the target follows <see cref="INoiseScheduler{T}.Config"/>'s prediction type in the
/// variance-preserving parameterization x_t = sqrt(a_t) x_0 + sqrt(1 - a_t) eps: the noise for epsilon prediction,
/// sqrt(a_t) eps - sqrt(1 - a_t) x_0 for v-prediction and x_0 for sample prediction.
/// </remarks>
public interface INoiseSchedulerTrainingTarget<T>
{
    /// <summary>
    /// The value the model should output for the sample <c>AddNoise(originalSample, noise, timestep)</c>.
    /// </summary>
    /// <param name="originalSample">The clean sample x_0.</param>
    /// <param name="noise">The Gaussian noise that was added.</param>
    /// <param name="timestep">The training timestep.</param>
    Vector<T> GetTrainingTarget(Vector<T> originalSample, Vector<T> noise, int timestep);
}
