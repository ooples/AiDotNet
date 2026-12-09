namespace AiDotNet.Interfaces;

/// <summary>
/// A model whose <c>Train</c> fits it completely with its own method: a closed-form solve (linear and ridge
/// regression), tree induction (decision trees, forests, boosting), a kernel or quadratic-programming solver
/// (support vector machines), or its own epoch loop.
/// </summary>
/// <remarks>
/// <para>
/// A gradient-based optimizer does not call <c>Train</c>. It starts from its own initial parameters and steps them
/// along the loss gradient, so configured on one of these models it replaces the model's fit with a different, usually
/// far worse, one: ridge regression on unscaled housing data scored R² -1097 under Adam against 0.979 from its own
/// closed-form solution.
/// </para>
/// <para>
/// <c>AiModelBuilder</c> therefore trains a model that declares <see cref="FitsInTrain"/> through its <c>Train</c>
/// whatever gradient optimizer was configured, and says so with a warning. Federated, distributed and
/// knowledge-distillation training, which are gradient methods by definition, keep the configured optimizer.
/// </para>
/// <para><b>For Beginners:</b> Some models learn by solving their problem directly instead of taking many small
/// steps. For those, an optimizer such as Adam is not just unnecessary, it produces a worse model. This interface is
/// how a model tells the builder "train me with my own method".</para>
/// </remarks>
public interface IDirectFitModel
{
    /// <summary>
    /// Gets whether <c>Train</c> alone produces the fitted model, so an outer gradient optimizer must not replace it.
    /// </summary>
    /// <remarks>
    /// A property rather than the interface alone, so a model derived from a direct-fit base that really is meant to
    /// be stepped by an outer optimizer can answer <c>false</c>.
    /// </remarks>
    bool FitsInTrain { get; }
}
