using AiDotNet.Configuration;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The compilation settings a builder configured for this model, applied around the model's own predict and train
/// calls on whichever thread makes them, and restored when the call returns.
/// </summary>
public abstract partial class NeuralNetworkBase<T>
{
    private CompilationOptions? _ownCompilationOptions;
    private JitCompilationConfig? _ownJitCompilationConfig;

    /// <summary>
    /// Makes <paramref name="options"/> (with the explicit JIT overrides <paramref name="jitConfig"/>, if any) this
    /// model's compilation settings: every later predict or train call runs under them on its calling thread, whatever
    /// that thread had, and leaves the thread as it found it. Set by the builder that configured the model; a model
    /// no builder configured follows its calling thread's settings, as before. Only the per-thread settings are scoped:
    /// the process default a build sets (<c>setAsProcessDefault</c>) and the process-wide Tensors backend policy (TF32,
    /// vendor libraries, autotune) stay process-level by contract and are neither applied per call nor restored. A
    /// subclass that overrides <c>Predict(Tensor)</c> gets these settings only if it calls <c>base.Predict</c>.
    /// </summary>
    internal void UseOwnCompilationSettings(CompilationOptions options, JitCompilationConfig? jitConfig)
    {
        _ownCompilationOptions = new CompilationOptions(options);
        _ownJitCompilationConfig = jitConfig;
    }

    /// <summary>The settings <see cref="UseOwnCompilationSettings"/> gave this model, or <c>null</c>.</summary>
    internal CompilationOptions? OwnCompilationOptions => _ownCompilationOptions;

    /// <summary>
    /// Applies this model's own compilation settings to the calling thread until the returned scope is disposed
    /// (<c>null</c>, changing nothing, when it has none). Synchronous callers only: dispose on the same thread. A
    /// <c>Predict(Tensor)</c> override that does not call <c>base.Predict</c> pushes it itself.
    /// </summary>
    private protected CompilationRuntimeSettings.ThreadScope? PushOwnCompilationSettings()
        => _ownCompilationOptions is { } own ? CompilationRuntimeSettings.Push(own, _ownJitCompilationConfig) : null;
}
