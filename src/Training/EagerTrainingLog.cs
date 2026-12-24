using System.Threading;

namespace AiDotNet.Training;

/// <summary>
/// The training steps of one build that did not run on a compiled plan, and why.
/// </summary>
/// <remarks>
/// <para>
/// A build trains clones and sub-models, and an eager step can start in the network, in the shared tape stepper or in an
/// optimizer that asks a network for its gradients. So the log belongs to the build's flow of control, not to a model: every
/// eager step taken below <see cref="Collect"/> is recorded, whichever instance took it. Outside a build nothing is recorded.
/// </para>
/// </remarks>
internal sealed class EagerTrainingLog
{
    /// <summary>The reason every gate gives when compilation is turned off.</summary>
    internal const string CompilationTurnedOff = "TensorCodecOptions.EnableCompilation = false";

    /// <summary>The start of the reason a network gives when its own options turn the compiled step off.</summary>
    internal const string DisabledByModelConfiguration = "disabled by ";

    /// <summary>The start of every reason that is the caller's choice and not a fallback.</summary>
    internal const string ChosenPrefix = "eager training was chosen: ";

    // Each prefix a session or network puts before the cause when it repeats it on the steps after the first.
    private static readonly string[] RepeatedCausePrefixes =
    {
        "fused path sticky-disabled from a prior fallback: ",
        "fused path sticky-disabled from prior fallback: ",
    };

    private static readonly AsyncLocal<EagerTrainingLog?> s_current = new();

    // A step runs on one thread from start to end. An eager step inside another one is part of that step.
    [ThreadStatic]
    private static EagerTrainingLog? t_openStep;

    private readonly object _gate = new();
    private readonly EagerTrainingLog? _outer;
    private readonly List<string> _reasons = new();
    private int _steps;
    private int _stepsWithoutGradient;
    private bool _everyStepDisconnected = true;

    private EagerTrainingLog(EagerTrainingLog? outer) => _outer = outer;

    /// <summary>How many steps ran eagerly.</summary>
    internal int StepCount
    {
        get { lock (_gate) return _steps; }
    }

    /// <summary>Every distinct reason once, in the order they first occurred; null when no step ran eagerly.</summary>
    internal string? Reason
    {
        get { lock (_gate) return _reasons.Count == 0 ? null : string.Join("; ", _reasons); }
    }

    /// <summary>
    /// How many steps ran, when none of them gave any weight a gradient: the training changed nothing. 0 otherwise.
    /// </summary>
    internal int StepsOfTrainingWithoutGradient
    {
        get { lock (_gate) return _everyStepDisconnected && _stepsWithoutGradient >= _steps ? _stepsWithoutGradient : 0; }
    }

    // A zero vector alone says nothing about the connection to the loss.
    internal static void RecordGradientVector(bool anyNonZero)
        => RecordGradients(anyNonZero ? true : null);

    /// <summary>Records whether a step reached any weight. Null means the producer cannot establish connectivity.</summary>
    internal static void RecordGradients(bool? any)
    {
        for (var log = s_current.Value; log is not null; log = log._outer)
        {
            lock (log._gate)
            {
                if (any != false) log._everyStepDisconnected = false;
                else log._stepsWithoutGradient++;
            }
        }
    }

    /// <summary>
    /// Starts collecting for the calling async method and everything it calls. A build inside another build counts for both.
    /// Call it from an async method: its caller then keeps the log it had.
    /// </summary>
    internal static EagerTrainingLog Collect() => s_current.Value = new EagerTrainingLog(s_current.Value);

    /// <summary>Records one eager step, which lasts until the returned scope is disposed.</summary>
    internal static StepScope Step(string? reason)
    {
        var current = s_current.Value;
        if (current is null || ReferenceEquals(current, t_openStep)) return default;
        string described = Describe(reason);
        for (var log = current; log is not null; log = log._outer) log.Add(described);
        return new StepScope(current);
    }

    /// <summary>Line search probes are part of the optimizer's update, even when they evaluate another gradient.</summary>
    internal static StepScope Trial() => s_current.Value is { } current ? new StepScope(current) : default;

    private void Add(string reason)
    {
        lock (_gate)
        {
            _steps++;
            if (!_reasons.Contains(reason)) _reasons.Add(reason);
        }
    }

    private static string Describe(string? reason)
    {
        if (reason is null || reason.Trim().Length == 0) return "this training step has no compiled form";
        foreach (string prefix in RepeatedCausePrefixes)
        {
            if (reason.StartsWith(prefix, StringComparison.Ordinal)) reason = reason.Substring(prefix.Length);
        }

        if (reason == CompilationTurnedOff) return ChosenPrefix + "compilation is turned off";
        return reason.StartsWith(DisabledByModelConfiguration, StringComparison.Ordinal) ? ChosenPrefix + reason : reason;
    }

    /// <summary>An eager step in progress. The default value is no step.</summary>
    internal readonly struct StepScope : IDisposable
    {
        private readonly bool _open;
        private readonly EagerTrainingLog? _previous;

        internal StepScope(EagerTrainingLog current)
        {
            _open = true;
            _previous = t_openStep;
            t_openStep = current;
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_open) t_openStep = _previous;
        }
    }
}
