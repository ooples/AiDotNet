namespace AiDotNet.Enums;

/// <summary>
/// Identifies the optimizer a research paper specifies for a model.
/// </summary>
/// <remarks>
/// <para>
/// Used by <see cref="AiDotNet.Attributes.PaperOptimizerAttribute"/> so a model can declare which
/// optimizer its paper trains with, alongside the hyperparameters that paper states.
/// </para>
/// <para><b>For Beginners:</b> Research papers do not just pick a learning rate — they pick an
/// optimizer too, and the two go together. A learning rate that is right for SGD is usually wrong
/// for Adam. Recording which optimizer the paper used is what makes its other numbers meaningful.
/// </para>
/// <para>
/// An enum rather than a string so a typo cannot silently produce a model that matches no
/// optimizer and quietly keeps the library default.
/// </para>
/// </remarks>
public enum OptimizerKind
{
    /// <summary>The paper does not state an optimizer, or it has not been recorded yet.</summary>
    /// <remarks>
    /// The default. A declaration left at <see cref="Unspecified"/> contributes no hyperparameters,
    /// so the model keeps the library defaults rather than inheriting a guess.
    /// </remarks>
    Unspecified = 0,

    /// <summary>Stochastic gradient descent.</summary>
    Sgd,

    /// <summary>SGD with momentum.</summary>
    SgdMomentum,

    /// <summary>Adam (Kingma and Ba, 2015).</summary>
    Adam,

    /// <summary>AdamW, Adam with decoupled weight decay (Loshchilov and Hutter, 2019).</summary>
    AdamW,

    /// <summary>Adam with 8-bit optimizer state.</summary>
    Adam8Bit,

    /// <summary>RMSProp.</summary>
    RmsProp,

    /// <summary>Adagrad.</summary>
    Adagrad,

    /// <summary>Adadelta.</summary>
    Adadelta,

    /// <summary>Adamax.</summary>
    Adamax,

    /// <summary>Nadam, Adam with Nesterov momentum.</summary>
    Nadam,

    /// <summary>LAMB, layer-wise adaptive moments for large-batch training.</summary>
    Lamb,

    /// <summary>Lion (Chen et al., 2023).</summary>
    Lion,

    /// <summary>L-BFGS, limited-memory quasi-Newton.</summary>
    LBfgs,

    /// <summary>Adafactor: Adam-style adaptivity with factored, O(n+m) second moments.</summary>
    /// <remarks>
    /// Shazeer and Stern 2018. Used where the optimizer state would otherwise rival the model:
    /// AudioPaLM and SPEAR-TTS both train with it.
    /// </remarks>
    Adafactor,

    /// <summary>Schedule-Free AdamW: no learning-rate schedule, by iterate averaging.</summary>
    /// <remarks>
    /// Defazio et al. 2024. Used where the run length is not known in advance; Moonshine trains
    /// with it.
    /// </remarks>
    ScheduleFreeAdamW,

    /// <summary>D-Adaptation Adam: Adam whose step size is estimated from the iterates.</summary>
    /// <remarks>
    /// Defazio and Mishchenko 2023. MusicGen trains its 300M model with it (Copet et al. 2023, Sec. 3.1).
    /// </remarks>
    DAdaptAdam,

    /// <summary>RAdam, Adam with a rectified adaptive learning rate (Liu et al. 2020).</summary>
    /// <remarks>Parallel WaveGAN trains with it (Yamamoto et al. 2020, §4.1.2).</remarks>
    RAdam,

    /// <summary>ScaledAdam: Adam scaled by each tensor's rms, learning each tensor's scale (k2-fsa icefall).</summary>
    /// <remarks>GPT-SoVITS trains its text-to-semantic model with it (AR/modules/optim.py).</remarks>
    ScaledAdam,

    /// <summary>Muon: momentum orthogonalized by Newton-Schulz for hidden matrices, AdamW for the rest.</summary>
    /// <remarks>
    /// Jordan et al. 2024, with the weight decay and update scale of Liu et al. 2025 (Moonlight). Kimi-VL trains all
    /// its parameters with it (Kimi-VL Technical Report, Sec. 2.2).
    /// </remarks>
    Muon,
}
