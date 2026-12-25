using System.Globalization;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.LearningRateSchedulers;

/// <summary>
/// The learning-rate schedule of one of a network's optimizers as the network's file holds it: which schedule, how far it
/// got, and when it steps.
/// </summary>
/// <remarks>
/// A schedule <see cref="LearningRateSchedulerCheckpointFactory"/> can build again is written whole. Any other (one computed
/// by a function, a class of the caller) is written as its name, its position and some of its rates: a network that creates
/// the same schedule itself is recognized by those rates and continues at the position.
/// </remarks>
internal sealed class SavedSchedule
{
    // Steps 0, 1, 2, 4, ... 65536: the warmup, the start and the length of a schedule show in one of them.
    private const int SampledRates = 18;

    private const double RateTolerance = 1e-9;

    private readonly string _state;
    private readonly bool _complete;
    private readonly double[] _rates;

    private SavedSchedule(string optimizerType, string typeName, string state, SchedulerStepMode stepMode, bool isCallers, bool complete, double[] rates)
    {
        OptimizerType = optimizerType;
        TypeName = typeName;
        _state = state;
        StepMode = stepMode;
        IsCallers = isCallers;
        _complete = complete;
        _rates = rates;
    }

    /// <summary>The optimizer's type, without its type arguments.</summary>
    public string OptimizerType { get; }

    /// <summary>The schedule's full type name. It is only compared, never used to create anything.</summary>
    public string TypeName { get; }

    public SchedulerStepMode StepMode { get; }

    /// <summary>Whether a caller chose the schedule. Such a schedule is never fitted to the length of a run.</summary>
    public bool IsCallers { get; }

    /// <summary>The state to rebuild the schedule from, or null when the file cannot hold the schedule.</summary>
    public string? CompleteState => _complete ? _state : null;

    /// <summary>A schedule known only by its name, from the settings a network's constructor was given.</summary>
    public static SavedSchedule Named(string typeName)
        => new(string.Empty, typeName, "{}", SchedulerStepMode.StepPerBatch, isCallers: true, complete: false, Array.Empty<double>());

    /// <param name="scheduler">The optimizer's schedule.</param>
    /// <param name="stepMode">When the optimizer steps it.</param>
    /// <param name="optimizer">The optimizer's type.</param>
    /// <param name="callersOptimizer">Whether the optimizer came with its schedule from a caller.</param>
    public static SavedSchedule? Capture(ILearningRateScheduler? scheduler, SchedulerStepMode stepMode, Type optimizer, bool callersOptimizer)
    {
        if (scheduler is null) return null;
        bool isCallers = callersOptimizer || CallersSchedule.Is(scheduler);
        // Saved again before it was set again: the file still says what is missing.
        if (scheduler is MissingSchedule missing)
            return new SavedSchedule(NameOf(optimizer), missing.Saved.TypeName, missing.Saved._state, stepMode,
                missing.Saved.IsCallers, complete: false, missing.Saved._rates);

        try
        {
            string state = JsonConvert.SerializeObject(LearningRateSchedulerCheckpointFactory.CaptureState(scheduler));
            return new SavedSchedule(NameOf(optimizer), NameOf(scheduler.GetType()), state, stepMode, isCallers, complete: true,
                Array.Empty<double>());
        }
        catch (NotSupportedException)
        {
            // Named below instead of stopping the save.
        }

        return new SavedSchedule(NameOf(optimizer), NameOf(scheduler.GetType()), DescribeProgress(scheduler), stepMode, isCallers,
            complete: false, SampleRates(scheduler));
    }

    public bool WasHeldBy(Type optimizer) => string.Equals(OptimizerType, NameOf(optimizer), StringComparison.Ordinal);

    /// <summary>Whether <paramref name="current"/> is the schedule that could not be written, wherever it stands.</summary>
    public bool IsRecognizedIn(ILearningRateScheduler? current)
    {
        if (current is null || _rates.Length != SampledRates || !string.Equals(NameOf(current.GetType()), TypeName, StringComparison.Ordinal))
            return false;
        var rates = SampleRates(current);
        for (int i = 0; i < rates.Length; i++)
        {
            // A schedule that gives no rate for any step tells nothing about itself.
            if (double.IsNaN(_rates[i]) || double.IsNaN(rates[i])) return false;
            if (Math.Abs(rates[i] - _rates[i]) > RateTolerance * Math.Max(Math.Abs(rates[i]), Math.Abs(_rates[i]))) return false;
        }

        return true;
    }

    public Dictionary<string, object> ReadState()
        => JsonConvert.DeserializeObject<Dictionary<string, object>>(_state)
            ?? throw new InvalidDataException($"The saved {TypeName} has no state.");

    public void Write(BinaryWriter writer)
    {
        writer.Write(OptimizerType);
        writer.Write(TypeName);
        writer.Write(_state);
        writer.Write((int)StepMode);
        writer.Write(IsCallers);
        writer.Write(_complete);
        writer.Write(_rates.Length);
        foreach (double rate in _rates) writer.Write(rate);
    }

    /// <exception cref="InvalidDataException">The file does not describe a schedule. Nothing has been changed yet.</exception>
    public static SavedSchedule Read(BinaryReader reader)
    {
        string optimizer = reader.ReadString(), type = reader.ReadString(), state = reader.ReadString();
        int stepMode = reader.ReadInt32();
        if (!Enum.IsDefined(typeof(SchedulerStepMode), stepMode))
            throw new InvalidDataException($"A saved learning-rate schedule has the invalid step mode {stepMode}.");
        bool isCallers = reader.ReadBoolean(), complete = reader.ReadBoolean();
        int count = reader.ReadInt32();
        if (count != 0 && count != SampledRates)
            throw new InvalidDataException($"A saved learning-rate schedule declares {count} rates.");
        var rates = new double[count];
        for (int i = 0; i < count; i++) rates[i] = reader.ReadDouble();

        var saved = new SavedSchedule(optimizer, type, state, (SchedulerStepMode)stepMode, isCallers, complete, rates);
        try
        {
            // Built once here, so that a damaged file is refused while the load can still be undone.
            var values = saved.ReadState();
            if (complete)
            {
                if (!LearningRateSchedulerCheckpointFactory.TryCreateBuiltInScheduler(type, values, out var scheduler))
                    throw new InvalidDataException($"The file names '{type}' as a schedule it holds, and this version has no such schedule.");
                scheduler.LoadState(values);
            }
        }
        catch (Exception ex) when (ex is JsonException or ArgumentException or FormatException or InvalidCastException
            or OverflowException or InvalidOperationException)
        {
            throw new InvalidDataException($"The saved learning-rate schedule '{type}' is damaged: {ex.Message}", ex);
        }

        return saved;
    }

    private static string NameOf(Type type)
    {
        var definition = type.IsGenericType ? type.GetGenericTypeDefinition() : type;
        return definition.FullName ?? definition.Name;
    }

    // A caller's schedule runs the caller's code here, and whatever that throws must not stop the network from being saved.
    private static string DescribeProgress(ILearningRateScheduler scheduler)
    {
        try
        {
            return JsonConvert.SerializeObject(scheduler.GetState());
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            return "{}";
        }
    }

    private static double[] SampleRates(ILearningRateScheduler scheduler)
    {
        var rates = new double[SampledRates];
        for (int i = 0; i < rates.Length; i++)
        {
            try
            {
                rates[i] = scheduler.GetLearningRateAtStep(i == 0 ? 0 : 1 << (i - 1));
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                rates[i] = double.NaN;
            }
        }

        return rates;
    }
}

/// <summary>
/// Stands where a loaded network's optimizer had a schedule its file cannot hold. The network predicts; a training step
/// says that the schedule has to be set again, because without it the rates would silently be others.
/// </summary>
internal sealed class MissingSchedule : ILearningRateScheduler
{
    private readonly string _path;

    public MissingSchedule(SavedSchedule saved, string path)
    {
        Saved = saved;
        _path = path;
    }

    public SavedSchedule Saved { get; }

    public double CurrentLearningRate => 0.0;

    public double BaseLearningRate => 0.0;

    public int CurrentStep => 0;

    public InvalidOperationException Refusal() => new(string.Format(CultureInfo.InvariantCulture,
        "The learning-rate schedule of {0} was a {1}, which a file cannot hold. The loaded network predicts; to train it on, set "
        + "the schedule again: give AiModelBuilder an optimizer (ConfigureOptimizer) and the schedule (ConfigureLearningRateScheduler), "
        + "or build the network in code with that schedule and load the file into it.", _path, Saved.TypeName));

    public double Step() => throw Refusal();

    public double Step(double metric) => throw Refusal();

    public double GetLearningRateAtStep(int step) => throw Refusal();

    public void Reset()
    {
    }

    public Dictionary<string, object> GetState() => new();

    public void LoadState(Dictionary<string, object> state)
    {
    }
}
