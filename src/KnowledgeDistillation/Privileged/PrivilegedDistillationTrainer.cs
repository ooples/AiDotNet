using AiDotNet.NeuralNetworks;

namespace AiDotNet.KnowledgeDistillation.Privileged;

/// <summary>
/// Trains a privileged teacher on <c>(x, x*, y)</c> and distills it into a student that sees only <c>x</c>, with
/// imitation weighted per sample by how inferable the teacher's call is from <c>x</c>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>Reached through the builder: <c>ConfigureKnowledgeDistillation</c> with a
/// <c>PrivilegedTeacher</c> and an imitation-gap weighted strategy. It joins the privileged-information pieces: an <see cref="IPrivilegedTeacherModel{T}"/> (for
/// example <see cref="Teachers.PrivilegedResidualTeacherModel{T}"/>), an
/// <see cref="IImitationGapWeightedDistillationStrategy{T}"/> (for example
/// <see cref="Strategies.AdvisorDistillationStrategy{T}"/>) and any <see cref="NeuralNetworkBase{T}"/> student. The
/// privileged inputs are read only here, while training; the student and the probe read the observable inputs.</para>
/// <para><b>For Beginners:</b> Give it today's data <c>x</c>, the future <c>x*</c> and the answers. It trains an oracle
/// teacher, then trains your student to copy the oracle wherever today's data could have told it the same thing.</para>
/// </remarks>
internal class PrivilegedDistillationTrainer<T>
{
    private readonly Random _random;

    /// <summary>
    /// Creates the trainer.
    /// </summary>
    /// <param name="teacher">The privileged teacher.</param>
    /// <param name="strategy">The imitation-gap weighted strategy.</param>
    /// <param name="options">The schedule; null uses the defaults.</param>
    public PrivilegedDistillationTrainer(
        IPrivilegedTeacherModel<T> teacher,
        IImitationGapWeightedDistillationStrategy<T> strategy,
        PrivilegedDistillationOptions? options = null)
    {
        Teacher = teacher ?? throw new ArgumentNullException(nameof(teacher));
        Strategy = strategy ?? throw new ArgumentNullException(nameof(strategy));
        // The option setters reject negative counts and a non-positive batch size, so every value read here is valid.
        Options = options ?? new PrivilegedDistillationOptions();
        _random = Options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(Options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>Gets the teacher.</summary>
    public IPrivilegedTeacherModel<T> Teacher { get; }

    /// <summary>Gets the strategy.</summary>
    public IImitationGapWeightedDistillationStrategy<T> Strategy { get; }

    /// <summary>Gets the schedule.</summary>
    public PrivilegedDistillationOptions Options { get; }

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Trains the teacher for <see cref="PrivilegedDistillationOptions.TeacherEpochs"/> passes.
    /// </summary>
    /// <param name="observable">The observable inputs, <c>[rows, ObservableInputSize]</c>.</param>
    /// <param name="privileged">The privileged inputs, <c>[rows, PrivilegedInputSize]</c>.</param>
    /// <param name="targets">The teacher's targets, <c>[rows, outputs]</c>.</param>
    /// <returns>The mean batch loss of the last pass.</returns>
    public double FitTeacher(Tensor<T> observable, Tensor<T> privileged, Tensor<T> targets)
    {
        int rows = RowCount(observable, privileged, targets);
        double last = 0.0;
        for (int epoch = 0; epoch < Options.TeacherEpochs; epoch++)
        {
            last = ForEachBatch(rows, batch => Teacher.TrainStep(
                Engine.TensorIndexSelect(observable, batch, 0),
                Engine.TensorIndexSelect(privileged, batch, 0),
                Engine.TensorIndexSelect(targets, batch, 0)));
        }

        return last;
    }

    /// <summary>
    /// Warms up the probe, then trains the student for <see cref="PrivilegedDistillationOptions.StudentEpochs"/> passes
    /// on the strategy's weighted loss, fitting the probe alongside.
    /// </summary>
    /// <param name="student">The student; it reads only <paramref name="observable"/>.</param>
    /// <param name="observable">The observable inputs, <c>[rows, ObservableInputSize]</c>.</param>
    /// <param name="privileged">The privileged inputs, <c>[rows, PrivilegedInputSize]</c>, read by the teacher only.</param>
    /// <param name="taskTargets">The fallback task loss's targets, <c>[rows, outputs]</c>, or null for none.</param>
    /// <param name="optimizer">The student's optimizer; null uses the student's own.</param>
    /// <param name="shouldStop">Given each student epoch and its mean batch loss, whether to stop there; null never stops.</param>
    /// <returns>The mean batch loss of the last pass.</returns>
    public double DistillStudent(
        NeuralNetworkBase<T> student,
        Tensor<T> observable,
        Tensor<T> privileged,
        Tensor<T>? taskTargets = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        Func<int, double, bool>? shouldStop = null)
    {
        if (student is null) throw new ArgumentNullException(nameof(student));
        int rows = RowCount(observable, privileged, taskTargets);
        var teacherLogits = Teacher.GetPrivilegedLogits(observable, privileged);
        // Checked before the probe or the student changes, so a rejected call leaves both as they were.
        int outputs = teacherLogits.Rank == 0 ? 0 : teacherLogits.Shape[teacherLogits.Rank - 1];
        if (taskTargets is not null && taskTargets.Shape[1] != outputs)
            throw new ArgumentException(
                $"Task targets have {taskTargets.Shape[1]} columns; the teacher has {outputs} outputs.", nameof(taskTargets));

        for (int epoch = 0; epoch < Options.ProbeWarmupEpochs; epoch++)
        {
            ForEachBatch(rows, batch => Strategy.FitProbe(
                Engine.TensorIndexSelect(observable, batch, 0),
                Engine.TensorIndexSelect(teacherLogits, batch, 0)));
        }

        double last = 0.0;
        for (int epoch = 0; epoch < Options.StudentEpochs; epoch++)
        {
            last = ForEachBatch(rows, batch =>
            {
                var x = Engine.TensorIndexSelect(observable, batch, 0);
                var teacher = Engine.TensorIndexSelect(teacherLogits, batch, 0);
                var targets = taskTargets is null ? null : Engine.TensorIndexSelect(taskTargets, batch, 0);
                for (int step = 0; step < Options.ProbeStepsPerBatch; step++)
                    Strategy.FitProbe(x, teacher);
                return student.TrainWithCustomLoss(
                    x, prediction => Strategy.ComputeWeightedLoss(prediction, teacher, x, targets), optimizer);
            });
            if (shouldStop is not null && shouldStop(epoch, last)) break;
        }

        return last;
    }

    /// <summary>
    /// The student's mean weighted loss over held-out rows, in inference mode. Nothing is trained.
    /// </summary>
    public double EvaluateStudent(
        NeuralNetworkBase<T> student, Tensor<T> observable, Tensor<T> privileged, Tensor<T> taskTargets)
    {
        int rows = RowCount(observable, privileged, taskTargets);
        var numOps = MathHelper.GetNumericOperations<T>();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        double sum = 0.0;
        for (int start = 0; start < rows; start += Options.BatchSize)
        {
            int count = Math.Min(Options.BatchSize, rows - start);
            var x = Engine.TensorNarrow(observable, 0, start, count).Contiguous();
            var loss = Strategy.ComputeWeightedLoss(
                student.Predict(x),
                Teacher.GetPrivilegedLogits(x, Engine.TensorNarrow(privileged, 0, start, count).Contiguous()),
                x,
                Engine.TensorNarrow(taskTargets, 0, start, count).Contiguous());
            sum += numOps.ToDouble(loss.GetFlat(0)) * count;
        }

        return sum / rows;
    }

    /// <summary>
    /// Returns the strategy's imitation weights for the teacher's privileged calls, <c>[rows]</c>.
    /// </summary>
    public Tensor<T> ComputeImitationWeights(Tensor<T> observable, Tensor<T> privileged)
        => Strategy.ComputeImitationWeights(observable, Teacher.GetPrivilegedLogits(observable, privileged));

    private double ForEachBatch(int rows, Func<Tensor<int>, T> step)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var order = new int[rows];
        for (int i = 0; i < rows; i++) order[i] = i;
        for (int i = rows - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        double total = 0.0;
        int batches = 0;
        // One batch size for the whole pass: selection and advancement agree even if a step changes the options.
        int batchSize = Options.BatchSize;
        for (int start = 0; start < rows; start += batchSize)
        {
            int count = Math.Min(batchSize, rows - start);
            var indices = new int[count];
            Array.Copy(order, start, indices, 0, count);
            total += numOps.ToDouble(step(new Tensor<int>(indices, new[] { count })));
            batches++;
        }

        return batches == 0 ? 0.0 : total / batches;
    }

    private static int RowCount(Tensor<T> observable, Tensor<T> privileged, Tensor<T>? third)
    {
        if (observable is null) throw new ArgumentNullException(nameof(observable));
        if (privileged is null) throw new ArgumentNullException(nameof(privileged));
        if (observable.Rank != 2 || privileged.Rank != 2)
            throw new ArgumentException("Observable and privileged inputs must be [rows, features].");
        int rows = observable.Shape[0];
        if (privileged.Shape[0] != rows || (third is not null && (third.Rank != 2 || third.Shape[0] != rows)))
            throw new ArgumentException("Every input must be a [rows, width] tensor with the same row count.");
        return rows;
    }
}
