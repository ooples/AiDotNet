using AiDotNet.Helpers;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// An exponential-moving-average teacher of a set of student layers (Tarvainen and Valpola 2017; BYOL; DINO; iBOT;
/// the EMA teacher of SigLIP 2's self-distillation and masked prediction): the teacher's parameters follow the
/// student's as <c>θ_t ← m·θ_t + (1 − m)·θ_s</c> and are never trained.
/// </summary>
/// <remarks>
/// The student is a set of layers, or a whole model (a distillation student whose averaged weights are the result).
/// The teacher shares the student's layers and holds only its own parameter vectors: <see cref="Run"/> swaps the
/// teacher's parameters in, runs the forward pass without recording gradients, and restores the student's. A layer
/// whose parameters materialize after the teacher was taken (layers resolve their input width on first use) is
/// copied from the student when first seen.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class EmaTeacher<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly IEngine _engine;
    private readonly IReadOnlyList<(Func<Vector<T>> Read, Action<Vector<T>> Write)> _student;
    private Vector<T>[]? _teacher;

    public EmaTeacher(IEngine engine, IReadOnlyList<ILayer<T>> layers, double momentum)
        : this(engine, ParametersOf(layers), momentum)
    {
    }

    /// <summary>Averages parameter groups given by how each is read and written.</summary>
    public EmaTeacher(
        IEngine engine, IReadOnlyList<(Func<Vector<T>> Read, Action<Vector<T>> Write)> student, double momentum)
    {
        _engine = engine ?? throw new ArgumentNullException(nameof(engine));
        _student = student ?? throw new ArgumentNullException(nameof(student));
        if (!(momentum >= 0 && momentum <= 1)) throw new ArgumentOutOfRangeException(nameof(momentum), "The momentum must lie in [0, 1].");
        Momentum = momentum;
    }

    /// <summary>The EMA momentum <c>m</c>.</summary>
    public double Momentum { get; }

    private static (Func<Vector<T>> Read, Action<Vector<T>> Write)[] ParametersOf(IReadOnlyList<ILayer<T>> layers)
        => (layers ?? throw new ArgumentNullException(nameof(layers)))
            .Select(layer => ((Func<Vector<T>>)layer.GetParameters, (Action<Vector<T>>)layer.SetParameters)).ToArray();

    /// <summary>The teacher's parameters, one vector per layer or parameter group (empty before the teacher is taken).</summary>
    internal IReadOnlyList<Vector<T>> Parameters => _teacher ?? Array.Empty<Vector<T>>();

    /// <summary>How many times <see cref="Update"/> has moved the teacher.</summary>
    public long Updates { get; private set; }

    /// <summary>Continues a teacher saved from <see cref="Parameters"/> after <paramref name="updates"/> updates.</summary>
    /// <exception cref="InvalidOperationException">The saved teacher does not fit the student's parameters.</exception>
    public void Load(IReadOnlyList<Vector<T>> parameters, long updates)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Count != _student.Count)
            throw new InvalidOperationException(
                $"The saved average has {parameters.Count} parameter groups; this student has {_student.Count}.");
        for (int i = 0; i < _student.Count; i++)
        {
            int length = _student[i].Read().Length;
            if (parameters[i].Length != length)
                throw new InvalidOperationException(
                    $"The saved average has {parameters[i].Length} values in parameter group {i}; this student has {length}.");
        }

        _teacher = parameters.Select(Copy).ToArray();
        Updates = updates;
    }

    /// <summary>Moves the teacher toward the student: <c>θ_t ← m·θ_t + (1 − m)·θ_s</c>; the first call copies the student.</summary>
    public void Update() => Update(Momentum);

    /// <summary><see cref="Update()"/> with the momentum of this update, for averages whose momentum grows.</summary>
    public void Update(double momentum)
    {
        var teacher = Synchronized();
        var rate = NumOps.FromDouble(1 - momentum);
        // The teacher outlives the step: copy each result out of the engine, whose buffers may be per-step arena scratch.
        for (int i = 0; i < _student.Count; i++)
            teacher[i] = Copy(_engine.Lerp(teacher[i], _student[i].Read(), rate));
        Updates++;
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
    /// Writes the teacher's parameters into the student and returns the student's own, for <see cref="Restore"/>.
    /// Without a restore, the student keeps the averaged parameters.
    /// </summary>
    public IReadOnlyList<Vector<T>> SwapIn()
    {
        var teacher = Synchronized();
        var student = _student.Select(group => Copy(group.Read())).ToArray();
        try
        {
            // Copies: a layer may keep the vector it is given, and training would then move the teacher's own.
            for (int i = 0; i < _student.Count; i++) _student[i].Write(Copy(teacher[i]));
        }
        catch
        {
            Restore(student);
            throw;
        }

        return student;
    }

    /// <summary>Writes back the student parameters that <see cref="SwapIn"/> returned.</summary>
    public void Restore(IReadOnlyList<Vector<T>> student)
    {
        if (student is null) throw new ArgumentNullException(nameof(student));
        for (int i = 0; i < _student.Count; i++) _student[i].Write(student[i]);
    }

    // The teacher's vectors, taken from the student for any layer the teacher has not yet seen at its current size.
    private Vector<T>[] Synchronized()
    {
        var previous = _teacher;
        var teacher = new Vector<T>[_student.Count];
        for (int i = 0; i < _student.Count; i++)
        {
            var student = _student[i].Read();
            teacher[i] = previous is not null && previous[i].Length == student.Length ? previous[i] : Copy(student);
        }
        _teacher = teacher;
        return teacher;
    }

    private static Vector<T> Copy(Vector<T> parameters) => Vector<T>.FromArray(parameters.ToArray());
}
