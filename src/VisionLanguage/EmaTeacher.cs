using AiDotNet.Helpers;
using AiDotNet.Training;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// An exponential moving average of a set of student weights (Tarvainen and Valpola 2017; BYOL; DINO; iBOT; the EMA teacher of
/// SigLIP 2; the averaged weights detectors are evaluated with): the average follows the student as
/// <c>θ_t ← m·θ_t + (1 − m)·θ_s</c> and is never trained.
/// </summary>
/// <remarks>
/// <para>
/// The student is a set of layers, a whole model (a distillation student whose averaged weights are the result), or the live
/// tensors of a model. The teacher shares the student's layers and holds only its own values: <see cref="Run"/> swaps the
/// teacher's in, runs the forward pass without recording gradients, and restores the student's. A layer whose parameters
/// materialize after the teacher was taken (layers resolve their input width on first use) is copied from the student when
/// first seen.
/// </para>
/// <para>
/// With warmup steps the momentum after the n-th update is <c>m·(1 − exp(−n / warmup))</c>, as in the ModelEMA of
/// ultralytics and RT-DETR: the early average forgets the untrained weights quickly.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class EmaTeacher<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly IEngine _engine;
    private readonly double _warmupSteps;

    // Copies the student's values, into an earlier copy's storage where the student allows it, and writes values back.
    private readonly Func<Tensor<T>[]?, Tensor<T>[]> _capture;
    private readonly Action<Tensor<T>[]> _write;
    private Tensor<T>[]? _teacher;
    private Tensor<T>[]? _copy;

    public EmaTeacher(IEngine engine, IReadOnlyList<ILayer<T>> layers, double momentum)
        : this(engine, ParametersOf(layers), momentum)
    {
    }

    /// <summary>Averages parameter groups given by how each is read and written.</summary>
    public EmaTeacher(
        IEngine engine, IReadOnlyList<(Func<Vector<T>> Read, Action<Vector<T>> Write)> student, double momentum)
        : this(engine, momentum, 0,
            _ => (student ?? throw new ArgumentNullException(nameof(student))).Select(group => ToTensor(group.Read())).ToArray(),
            values =>
            {
                // Copies: a layer may keep the vector it is given, and training would then move the teacher's own.
                for (int i = 0; i < values.Length; i++) student[i].Write(ToVector(values[i]));
            })
    {
        if (student is null) throw new ArgumentNullException(nameof(student));
    }

    /// <summary>Averages live tensors, which are read and written in place, on the device that holds them.</summary>
    /// <param name="engine">The engine that computes the average.</param>
    /// <param name="student">The student's tensors, the same ones in the same order at every call.</param>
    /// <param name="momentum">The final momentum.</param>
    /// <param name="warmupSteps">The time constant, in updates, of the momentum's rise from 0; 0 for none.</param>
    public EmaTeacher(IEngine engine, Func<IReadOnlyList<Tensor<T>>> student, double momentum, double warmupSteps)
        : this(engine, momentum, warmupSteps, copy => Capture(student(), copy), values => TensorCheckpoint<T>.Restore(student(), values))
    {
        if (student is null) throw new ArgumentNullException(nameof(student));
    }

    private EmaTeacher(IEngine engine, double momentum, double warmupSteps, Func<Tensor<T>[]?, Tensor<T>[]> capture, Action<Tensor<T>[]> write)
    {
        _engine = engine ?? throw new ArgumentNullException(nameof(engine));
        if (!(momentum >= 0 && momentum <= 1)) throw new ArgumentOutOfRangeException(nameof(momentum), "The momentum must lie in [0, 1].");
        if (!(warmupSteps >= 0)) throw new ArgumentOutOfRangeException(nameof(warmupSteps), "The warmup cannot be negative.");
        Momentum = momentum;
        _warmupSteps = warmupSteps;
        _capture = capture;
        _write = write;
    }

    /// <summary>The EMA momentum <c>m</c> after any warmup.</summary>
    public double Momentum { get; }

    private static (Func<Vector<T>> Read, Action<Vector<T>> Write)[] ParametersOf(IReadOnlyList<ILayer<T>> layers)
        => (layers ?? throw new ArgumentNullException(nameof(layers)))
            .Select(layer => ((Func<Vector<T>>)layer.GetParameters, (Action<Vector<T>>)layer.SetParameters)).ToArray();

    private static Tensor<T>[] Capture(IReadOnlyList<Tensor<T>> student, Tensor<T>[]? copy)
        => TensorCheckpoint<T>.Capture(student, copy is not null && SameShapes(student, copy) ? copy : null);

    private static bool SameShapes(IReadOnlyList<Tensor<T>> student, Tensor<T>[] copy)
        => student.Count == copy.Length && !copy.Where((tensor, i) => !tensor.Shape.ToArray().SequenceEqual(student[i].Shape.ToArray())).Any();

    /// <summary>The teacher's parameters, one vector per layer, parameter group or tensor (empty before the teacher is taken).</summary>
    internal IReadOnlyList<Vector<T>> Parameters => _teacher is null ? Array.Empty<Vector<T>>() : _teacher.Select(ToVector).ToArray();

    /// <summary>How many times <see cref="Update"/> has moved the teacher.</summary>
    public long Updates { get; private set; }

    /// <summary>Continues a teacher saved from <see cref="Parameters"/> after <paramref name="updates"/> updates.</summary>
    /// <exception cref="InvalidOperationException">The saved teacher does not fit the student's parameters.</exception>
    public void Load(IReadOnlyList<Vector<T>> parameters, long updates)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        var student = _capture(null);
        if (parameters.Count != student.Length)
            throw new InvalidOperationException(
                $"The saved average has {parameters.Count} parameter groups; this student has {student.Length}.");
        for (int i = 0; i < student.Length; i++)
        {
            if (parameters[i].Length != student[i].Length)
                throw new InvalidOperationException(
                    $"The saved average has {parameters[i].Length} values in parameter group {i}; this student has {student[i].Length}.");
        }

        _teacher = parameters.Select((values, i) => new Tensor<T>(values.ToArray(), student[i].Shape.ToArray())).ToArray();
        Updates = updates;
    }

    /// <summary>Takes the teacher from the student as it is now, unless it has been taken.</summary>
    public void Start()
    {
        if (_teacher is null) Synchronize(_copy = _capture(_copy));
    }

    /// <summary>Moves the teacher toward the student: <c>θ_t ← m·θ_t + (1 − m)·θ_s</c>; the first call copies the student.</summary>
    public void Update()
    {
        var student = _copy = _capture(_copy);
        var teacher = Synchronize(student);
        Updates++;
        double momentum = _warmupSteps == 0 ? Momentum : Momentum * (1 - Math.Exp(-Updates / _warmupSteps));
        var rate = NumOps.FromDouble(1 - momentum);
        // The teacher outlives the step, whose arena may own the engine's results.
        using var noArena = Tensors.Helpers.TensorArena.Suspend();
        using var noGradient = new Tensors.Engines.Autodiff.NoGradScope<T>();
        for (int i = 0; i < student.Length; i++)
            TensorCheckpoint<T>.CopyValues(_engine.TensorLerp(teacher[i], student[i], rate), teacher[i]);
    }

    /// <summary>Runs <paramref name="forward"/> with the teacher's parameters and no gradient recording.</summary>
    public TResult Run<TResult>(Func<TResult> forward)
    {
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        var student = SwapIn();
        try
        {
            using (new Tensors.Engines.Autodiff.NoGradScope<T>())
                return forward();
        }
        finally
        {
            Restore(student);
        }
    }

    /// <summary>
    /// Writes the teacher's parameters into the student and returns the student's own, for <see cref="Restore"/>, which must
    /// come before the next <see cref="Update"/>. Without a restore, the student keeps the averaged parameters.
    /// </summary>
    public Tensor<T>[] SwapIn()
    {
        var student = _copy = _capture(_copy);
        var teacher = Synchronize(student);
        try
        {
            _write(teacher);
        }
        catch
        {
            Restore(student);
            throw;
        }

        return student;
    }

    /// <summary>Writes back the student parameters that <see cref="SwapIn"/> returned.</summary>
    public void Restore(Tensor<T>[] student) => _write(student ?? throw new ArgumentNullException(nameof(student)));

    // The teacher's values, taken from the student for any layer the teacher has not yet seen at its current size.
    private Tensor<T>[] Synchronize(Tensor<T>[] student)
    {
        var previous = _teacher;
        return _teacher = student.Select((values, i) => previous is not null && i < previous.Length && previous[i].Length == values.Length
            ? previous[i] : new Tensor<T>(values.ToArray(), values.Shape.ToArray())).ToArray();
    }

    private static Tensor<T> ToTensor(Vector<T> parameters) => new(parameters.ToArray(), new[] { parameters.Length });

    private static Vector<T> ToVector(Tensor<T> values) => Vector<T>.FromArray(values.ToArray());
}
