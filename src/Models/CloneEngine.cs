using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;

namespace AiDotNet.Models;

/// <summary>
/// Executes a <see cref="ClonePlan"/>: reconstructs an instance and carries its configuration.
/// </summary>
/// <remarks>
/// <para>
/// This is the single implementation of "copy the configuration" in the library. Everything that
/// clones routes through it, so a property cannot be carried correctly in one place and dropped in
/// another — which is the failure that 1802 hand-written clone paths made possible.
/// </para>
/// <para>
/// <b>Reconstruction rather than field copying.</b> A fresh instance is created and the plan's
/// entries are applied to it. Anything not in the plan is therefore whatever the constructor
/// produced, not a stale value carried over — so a derived or cached property is re-derived rather
/// than duplicated. scikit-learn's <c>clone()</c> works this way for the same reason; the
/// difference here is that the plan is generated and checked at compile time instead of relying on
/// a constructor convention verified only at test time.
/// </para>
/// </remarks>
public static partial class CloneEngine
{
    /// <summary>
    /// Stands in a recorded constructor for "pass this parameter's declared default".
    /// </summary>
    /// <remarks>
    /// Not a member name -- no C# member can be called this -- so it cannot collide with one. The
    /// same literal is spelled out in <c>ClonePlanGenerator</c>, which lives in the analyzer assembly
    /// and cannot be referenced from here; changing it there requires changing it here.
    /// </remarks>
    internal const string UseDefault = "=default";

    /// <summary>
    /// Rebuilds cloneable fitted topology when a fresh configuration shell exposes a different
    /// parameter surface from its trained source.
    /// </summary>
    /// <remarks>
    /// The flat parameter vector carries values, not structure. A learned expression/tree can
    /// therefore expose four scalar constants in the source and none in a fresh shell. Models that
    /// already declare serializable state remain authoritative; this narrowly bridges only an
    /// observed count mismatch, considers mutable cloneable fields, and keeps a candidate only when
    /// it moves the destination toward the exact expected count. Scratch and buffer fields are not
    /// topology and are excluded.
    /// </remarks>
    internal static void PrepareParameterTopology(
        object source,
        object destination,
        int expectedParameterCount,
        Func<int> getDestinationParameterCount)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (getDestinationParameterCount is null)
            throw new ArgumentNullException(nameof(getDestinationParameterCount));
        if (source.GetType() != destination.GetType()) return;

        // A fresh configuration shell has no resolved parameter layout until it is fitted, and a
        // fit-deferred layout cannot report a count at all -- it throws rather than answer zero,
        // precisely so an unfitted model is never mistaken for one with no parameters. There is
        // then no count mismatch to bridge, and the caller's Deserialize installs the fitted state
        // and resolves the layout straight after, so leave the destination alone.
        int currentCount;
        try
        {
            currentCount = getDestinationParameterCount();
        }
        catch (AiDotNet.Models.Parameters.ParameterLayoutNotReadyException)
        {
            return;
        }

        if (currentCount == expectedParameterCount) return;

        const BindingFlags Flags =
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly;
        for (var current = source.GetType(); current is not null; current = current.BaseType)
        {
            foreach (var field in current.GetFields(Flags))
            {
                if (field.IsStatic || field.IsInitOnly || field.IsLiteral) continue;
                if (field.GetCustomAttributesData().Any(attribute =>
                        attribute.AttributeType.Name is "ScratchAttribute" or "BufferAttribute"))
                    continue;

                object? sourceValue = field.GetValue(source);
                if (sourceValue is null) continue;

                MethodInfo? cloneMethod = sourceValue.GetType().GetMethod(
                    "Clone",
                    BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance,
                    binder: null,
                    Type.EmptyTypes,
                    modifiers: null);
                if (cloneMethod is null
                    || cloneMethod.ReturnType == typeof(void)
                    || !field.FieldType.IsAssignableFrom(cloneMethod.ReturnType))
                    continue;

                object? duplicate;
                try
                {
                    duplicate = cloneMethod.Invoke(sourceValue, null);
                }
                catch (Exception ex) when (ex is TargetInvocationException
                                           or ArgumentException
                                           or MethodAccessException)
                {
                    continue;
                }

                if (duplicate is null || ReferenceEquals(duplicate, sourceValue)) continue;

                object? previousValue = field.GetValue(destination);
                try
                {
                    field.SetValue(destination, duplicate);
                    long? candidateCount = CountOrUnknown(getDestinationParameterCount);
                    if (candidateCount == expectedParameterCount) return;

                    // The destination's count is known here (a deferred layout returned above), so keep a
                    // candidate only when it resolves to a count closer to the expected one. A candidate
                    // that defers the layout again is a regression and is undone like any other.
                    if (candidateCount is long candidate
                        && Math.Abs(expectedParameterCount - candidate) < Math.Abs((long)expectedParameterCount - currentCount))
                    {
                        currentCount = (int)candidate;
                    }
                    else
                    {
                        field.SetValue(destination, previousValue);
                    }
                }
                catch (Exception ex) when (ex is ArgumentException
                                           or FieldAccessException
                                           or TargetInvocationException
                                           or InvalidOperationException)
                {
                    try { field.SetValue(destination, previousValue); }
                    catch (Exception) { /* best-effort topology candidate rollback */ }
                }
            }
        }
    }

    /// <summary>The destination's parameter count, or null while its layout is still deferred.</summary>
    private static long? CountOrUnknown(Func<int> getParameterCount)
    {
        try
        {
            return getParameterCount();
        }
        catch (AiDotNet.Models.Parameters.ParameterLayoutNotReadyException)
        {
            return null;
        }
    }

    /// <summary>
    /// Creates a configuration copy of <paramref name="source"/>.
    /// </summary>
    /// <param name="source">The instance to copy.</param>
    /// <returns>A new instance of the same runtime type carrying the same configuration.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="source"/> is null.</exception>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the runtime type cannot be constructed without arguments.
    /// </exception>
    public static object CopyConfiguration(object source)
    {
        bool replaced = false;
        return CopyCore(source, asBuilt: false, ref replaced);
    }

    // The settings a model was built with, for each options object a model reports through GetOptions().
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ModelOptions, ModelOptions> s_builtOptions = new();

    /// <summary>
    /// Records the current settings of <paramref name="options"/> as the ones its model is being built with.
    /// </summary>
    /// <remarks>
    /// A model reports the options object it reads, so a caller can change a setting that only the constructor used,
    /// such as a width. The model must own <paramref name="options"/>: two models sharing one would share the record.
    /// </remarks>
    internal static void KeepAsBuilt(ModelOptions options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        var built = (ModelOptions)CopyConfiguration(options);
        s_builtOptions.Remove(options);
        s_builtOptions.Add(options, built);
    }

    /// <summary>
    /// Copies a model's configuration with the network the model has: options recorded by <see cref="KeepAsBuilt"/>
    /// construct the copy as they were at build time, and the copy then reports and reads the source's current settings.
    /// </summary>
    internal static object CopyAsBuilt(object source)
    {
        bool replaced = false;
        var copy = CopyCore(source, asBuilt: true, ref replaced);
        if (replaced) RestoreMutableConstructorConfiguration(source, copy);
        return copy;
    }

    private static object? BuiltValue(object? value, bool asBuilt, ref bool replaced)
    {
        if (!asBuilt || value is not ModelOptions options || !s_builtOptions.TryGetValue(options, out var built)) return value;
        replaced = true;
        return built;
    }

    private static object CopyCore(object source, bool asBuilt, ref bool replaced)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));

        var type = source.GetType();
        var plan = CloneRegistry.GetPlan(type);
        object clone;
        bool rebuilding = s_isRebuildingModel;
        s_isRebuildingModel = source is not ModelOptions;
        try
        {
            clone = Construct(type, plan, source, asBuilt, ref replaced);
        }
        finally
        {
            s_isRebuildingModel = rebuilding;
        }
        var pending = new List<(ClonePlanEntry Entry, object? Value)>();

        foreach (var entry in plan.Entries)
        {
            object? value;
            try
            {
                value = entry.Property.GetValue(source);
            }
            catch (TargetInvocationException ex)
            {
                // A getter that computes rather than returns. MultilayerPerceptronOptions.Optimizer
                // builds a default model on first read, so cloning triggers that construction and
                // any failure inside it surfaces here with a stack trace pointing at ModelHelper,
                // giving no sign that cloning caused it. Naming the type and property converts an
                // unrelated-looking exception into one that says where to look.
                throw new InvalidOperationException(
                    $"Reading {type.Name}.{entry.Property.Name} while cloning threw "
                    + $"{ex.InnerException?.GetType().Name ?? ex.GetType().Name}: "
                    + $"{ex.InnerException?.Message ?? ex.Message}. A property whose getter computes "
                    + "or lazily constructs is not configuration; mark it [NotConfiguration] so a "
                    + "clone re-derives it instead of reading it.",
                    ex.InnerException ?? ex);
            }

            pending.Add((entry, value));
        }

        Assign(type, clone, pending);
        CompleteRestoredOptions(source, clone);
        RebindSourceBoundOptimizers(source, clone);
        return clone;
    }

    [ThreadStatic]
    private static bool s_isRebuildingModel;

    /// <summary>
    /// Whether this thread is inside the constructor of a copy that receives its source's weights afterwards. A model that
    /// reads published weights in its constructor skips reading them then.
    /// </summary>
    internal static bool IsRebuildingModel => s_isRebuildingModel;

    /// <summary>
    /// Gives the copy its own optimizer wherever it would otherwise share the source's.
    /// </summary>
    /// <remarks>
    /// A model that owns its optimizer passes it to its constructor, and the constructor argument was read
    /// straight off the source: the copy was built holding the source's optimizer object, bound to the SOURCE
    /// model and carrying its moment state. Training the copy then stepped it with the original's Adam
    /// history - a NeuralNetwork clone's first step came out 0.000372 where the original's was 0.0005 - and
    /// anything the optimizer reads through its Model saw the original. The copy now gets an optimizer of the
    /// same type and configuration, bound to it, with fresh state, as a newly constructed model would.
    /// </remarks>
    internal static void RebindSourceBoundOptimizers(object source, object clone)
    {
        const BindingFlags Flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        // Two fields that hold one optimizer in the source hold one in the copy.
        var rebuilt = new Dictionary<object, object>(Helpers.TensorReferenceComparer<object>.Instance);
        for (var current = clone.GetType(); current is not null && current != typeof(object); current = current.BaseType)
        {
            foreach (var field in current.GetFields(Flags))
            {
                object? value = field.GetValue(clone);
                if (value is null || !IsOptimizer(value.GetType())) continue;
                var modelProperty = value.GetType().GetProperty("Model", BindingFlags.Instance | BindingFlags.Public);
                if (modelProperty is null) continue;
                // An optimizer made before the model, to be given to its constructor, names no model. The copy then holds
                // the very object the source trains with. A copy that is no model (options that carry an optimizer) keeps it.
                object? owner = modelProperty.GetValue(value);
                // A copy whose constructor bound the optimizer it was handed took the source's object as its own.
                bool sharedWithSource = ReferenceEquals(field.GetValue(source), value)
                    && (owner is null ? TakesAsModel(value.GetType(), clone) : ReferenceEquals(owner, clone));
                if (!ReferenceEquals(owner, source) && !sharedWithSource) continue;
                if (!rebuilt.TryGetValue(value, out var own)) rebuilt[value] = own = RebuildOptimizer(value, clone);
                field.SetValue(clone, own);
            }
        }
    }

    private static bool TakesAsModel(Type optimizer, object candidate)
        => optimizer.GetConstructors(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .Any(constructor => constructor.GetParameters() is { Length: > 0 } parameters
                && parameters[0].ParameterType.IsInstanceOfType(candidate));

    /// <summary>
    /// Whether a constructor argument read off <paramref name="source"/> is the optimizer its constructor built.
    /// </summary>
    /// <remarks>
    /// A caller cannot hand a constructor an optimizer bound to the model being constructed, or to a network that
    /// model creates, because neither exists yet. So an optimizer held in a READONLY field - only the constructor
    /// assigns it - and bound to the source or to a network the source holds is the constructor's own default.
    /// WGAN-GP builds Adam for its generator and critic from its options: replaying those made a copy built with
    /// different options train with the source's learning rate and betas, and step with the source's Adam moments.
    /// </remarks>
    private static bool IsConstructorBuiltOptimizer(Type type, string member, object source, object? value)
    {
        if (value is null || member.IndexOf('.') >= 0 || !IsOptimizer(value.GetType())) return false;
        const BindingFlags Flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        FieldInfo? field = null;
        for (var current = type; current is not null && field is null; current = current.BaseType)
            field = current.GetField(member, Flags);
        if (field is null || !field.IsInitOnly) return false;

        object? bound = value.GetType().GetProperty("Model", BindingFlags.Instance | BindingFlags.Public)?.GetValue(value);
        if (bound is null) return false;
        // Bound only after it was built: a caller made it and handed it to the constructor, which then bound it to the
        // model (MobileNetV3 given Adam). Dropping it gave the copy the constructor's default optimizer (RMSProp), so a
        // copy trained differently from the model and from a model built again the same way and loaded.
        if (value is AiDotNet.Optimizers.IRecordsConstructionModel { ModelGivenAtConstruction: false }) return false;
        if (ReferenceEquals(bound, source)) return true;

        for (var current = source.GetType(); current is not null && current != typeof(object); current = current.BaseType)
        {
            foreach (var held in current.GetFields(Flags))
            {
                if (!held.FieldType.IsValueType && ReferenceEquals(held.GetValue(source), bound)) return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Builds the copy leaving every optional loss argument to the constructor, and keeps it when the constructor chose the
    /// source's loss itself; null when there is no such argument or the source's loss is not the constructor's default.
    /// </summary>
    /// <remarks>
    /// A constructor's default loss is read back off the source like a caller's loss and was replayed as one. A model that
    /// tells the two apart (PIDNet trains the paper's three-head objective only when no loss was given) then built a copy
    /// that trained another objective than the source and a loaded model. An optimizer records whether its constructor was
    /// given the model (<see cref="AiDotNet.Optimizers.IRecordsConstructionModel"/>); a loss is made before the model and
    /// cannot, so the constructor is asked: a loss it builds by default that has the source's type and settings is its
    /// own. A caller's loss of another type or settings is replayed as before.
    /// </remarks>
    private static object? TryConstructWithDefaultLosses(
        Type type, IReadOnlyList<string> candidate, object source, ConstructorInfo constructor, object?[] arguments)
    {
        var parameters = constructor.GetParameters();
        List<int>? losses = null;
        for (int i = 0; i < parameters.Length && i < arguments.Length; i++)
        {
            if (parameters[i].IsOptional && arguments[i] is { } given && !ReferenceEquals(given, Type.Missing)
                && IsLossFunction(parameters[i].ParameterType) && IsLossFunction(given.GetType()))
                (losses ??= new List<int>()).Add(i);
        }

        if (losses is null) return null;
        var withDefaults = (object?[])arguments.Clone();
        // Give the probe its own configuration clones (e.g. NeuralNetworkArchitecture<T>) so that if the probe
        // is discarded because the caller supplied a non-default loss, it has not claimed or mutated arguments[].
        for (int i = 0; i < withDefaults.Length; i++)
        {
            if (withDefaults[i] is IConfigurationCloneable configuration)
                withDefaults[i] = configuration.CloneConfiguration();
        }
        foreach (int i in losses) withDefaults[i] = Type.Missing;
        object built;
        try
        {
            built = constructor.Invoke(BindingFlags.OptionalParamBinding, binder: null, withDefaults, culture: null);
        }
        catch (TargetInvocationException)
        {
            return null;
        }

        foreach (int i in losses)
        {
            if (!TryReadMember(type, candidate[i], source, out object? theirs)
                || !TryReadMember(type, candidate[i], built, out object? own)
                || !SameLossSettings(theirs, own, 0))
            {
                (built as IDisposable)?.Dispose();
                return null;
            }
        }

        return built;
    }

    private static bool IsLossFunction(Type type)
        => type.IsGenericType && type.GetGenericTypeDefinition() == typeof(AiDotNet.Interfaces.ILossFunction<>)
            || type.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(AiDotNet.Interfaces.ILossFunction<>));

    /// <summary>
    /// Whether two losses have one type and the same settings: every number, switch, name and array of them, and the
    /// losses they wrap. Other objects they hold (a reduction layout, a cache) are what training left, not settings.
    /// </summary>
    private static bool SameLossSettings(object? a, object? b, int depth)
    {
        if (a is null || b is null) return a is null && b is null;
        var type = a.GetType();
        if (type != b.GetType() || depth > 4) return false;
        for (var current = type; current is not null && current != typeof(object); current = current.BaseType)
        {
            foreach (var field in current.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                object? x = field.GetValue(a), y = field.GetValue(b);
                var fieldType = field.FieldType;
                if (fieldType.IsPrimitive || fieldType.IsEnum || fieldType == typeof(string) || fieldType == typeof(decimal)
                    || Nullable.GetUnderlyingType(fieldType) is not null)
                {
                    if (!Equals(x, y)) return false;
                }
                else if (x is Array xs && y is Array ys && xs.GetType().GetElementType() is { } element
                    && (element.IsPrimitive || element == typeof(string)))
                {
                    if (xs.Length != ys.Length) return false;
                    for (int i = 0; i < xs.Length; i++)
                        if (!Equals(xs.GetValue(i), ys.GetValue(i))) return false;
                }
                else if ((x is not null && IsLossFunction(x.GetType())) || (y is not null && IsLossFunction(y.GetType())))
                {
                    if (!SameLossSettings(x, y, depth + 1)) return false;
                }
            }
        }

        return true;
    }

    private static bool IsOptimizer(Type type) =>
        type.GetInterfaces().Any(i => i.IsGenericType && i.Name.StartsWith("IOptimizer", StringComparison.Ordinal));

    internal static object RebuildOptimizer(object optimizer, object model)
    {
        var type = optimizer.GetType();
        object? options = type.GetMethod("GetOptions", BindingFlags.Instance | BindingFlags.Public, null, Type.EmptyTypes, null)
            ?.Invoke(optimizer, null);
        object? optionsCopy = options is null ? null : CopyConfiguration(options);

        // The copied options still hold the source's schedule object, which each step of either optimizer would advance.
        var scheduleProperty = optionsCopy?.GetType().GetProperty("LearningRateScheduler", BindingFlags.Instance | BindingFlags.Public);
        if (scheduleProperty?.GetValue(optionsCopy) is LearningRateSchedulers.ILearningRateScheduler schedule)
            scheduleProperty.SetValue(optionsCopy, LearningRateSchedulers.LearningRateSchedulerBase.IndependentCopy(schedule));

        // Constructors vary (model, options), (model, options, engine = null), (model): take the first whose
        // leading parameter accepts the model, pass the copied options wherever their type fits, and let every
        // other parameter take its declared default.
        var constructors = type.GetConstructors(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .OrderByDescending(c => c.GetParameters().Length);
        foreach (var constructor in constructors)
        {
            var parameters = constructor.GetParameters();
            if (parameters.Length == 0 || !parameters[0].ParameterType.IsInstanceOfType(model)) continue;
            var arguments = new object?[parameters.Length];
            arguments[0] = model;
            bool usable = true;
            for (int i = 1; i < parameters.Length && usable; i++)
            {
                if (optionsCopy is not null && parameters[i].ParameterType.IsInstanceOfType(optionsCopy))
                    arguments[i] = optionsCopy;
                else if (parameters[i].HasDefaultValue)
                    arguments[i] = parameters[i].DefaultValue;
                else
                    usable = false;
            }

            if (!usable) continue;
            object rebuilt;
            try
            {
                rebuilt = constructor.Invoke(arguments);
            }
            catch (TargetInvocationException)
            {
                // A constructor that rejects these arguments: try the next shape.
                continue;
            }

            // The options carry the schedule at its position; the recipe that owns it is not an option.
            (rebuilt as AiDotNet.Optimizers.ISavedScheduleReceiver)?.AdoptRecipeOf(optimizer);
            return rebuilt;
        }
        throw new InvalidOperationException(
            $"Cannot give the copy its own {type.Name}: no constructor accepts the model with its options or defaults. " +
            "Sharing the source's optimizer would train the copy with the original's state.");
    }

    /// <summary>
    /// Reapplies mutable options that are part of constructor state after learned-state restore.
    /// </summary>
    /// <remarks>
    /// Some legacy base payloads deserialize their own options object in place or replace it with
    /// the base view. A derived model can intentionally hide that view with a more specific,
    /// read-only options member used by inference. Constructor replay creates the right independent
    /// object; this method restores its generated option properties after the payload has restored
    /// learned values, without teaching either base about a concrete model.
    /// </remarks>
    internal static void RestoreMutableConstructorConfiguration(object source, object destination)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (source.GetType() != destination.GetType()) return;

        var type = source.GetType();
        var plan = CloneRegistry.GetPlan(type);
        if (plan.ConstructorBindings.Count > 0)
        {
            RestoreBoundConstructorConfiguration(source, destination, plan);
            return;
        }
        var restored = new HashSet<string>(StringComparer.Ordinal);
        foreach (var candidate in plan.ConstructorCandidates)
        {
            foreach (var member in candidate)
            {
                if (member == UseDefault || !restored.Add(member)) continue;
                if (!TryReadMember(type, member, source, out object? sourceValue)
                    || sourceValue is not ModelOptions)
                    continue;
                if (!TryReadMember(type, member, destination, out object? destinationValue)
                    || destinationValue is not ModelOptions
                    || destinationValue.GetType() != sourceValue.GetType())
                    continue;

                var optionPlan = CloneRegistry.GetPlan(sourceValue.GetType());
                var pending = new List<(ClonePlanEntry Entry, object? Value)>(optionPlan.Entries.Count);
                foreach (var entry in optionPlan.Entries)
                    pending.Add((entry, entry.Property.GetValue(sourceValue)));
                Assign(sourceValue.GetType(), destinationValue, pending);
                CompleteRestoredOptions(sourceValue, destinationValue);
            }
        }
    }

    /// <summary>
    /// Carries whether the gradient-norm bound was chosen, which the bound's value does not tell: a caller can choose
    /// the default.
    /// </summary>
    private static void CopyMaxGradNormOrigin(object source, object destination)
    {
        if (source is Options.NeuralNetworkOptions from && destination is Options.NeuralNetworkOptions to)
            to.CopyMaxGradNormOriginFrom(from);
    }

    /// <summary>
    /// Takes from the source's options what assigning their public settings again has changed, such as whether the caller
    /// chose a value.
    /// </summary>
    private static void CompleteRestoredOptions(object source, object destination)
    {
        CopyMaxGradNormOrigin(source, destination);
        CopyChoices(source, destination);
        if (destination is IConfigurationCopyCompletion completion) completion.CompleteConfigurationCopy(source);
    }

    /// <summary>
    /// Runs <paramref name="assign"/>, which gives <paramref name="options"/> saved or copied settings. A setter that
    /// records a choice takes every assignment for one, but giving an untouched setting the value it has anyway is none.
    /// Counting it as one would, for example, clip a supplied optimizer's looser steps.
    /// </summary>
    internal static void AssignSettings(object options, Action assign)
    {
        var untouched = ChoicesOf(options.GetType()).Where(choice => choice.IsUntouched(options))
            .Select(choice => (Choice: choice, Before: choice.Property.GetValue(options))).ToList();
        assign();
        foreach (var (choice, before) in untouched) choice.ForgetUnlessNeeded(options, before);
    }

    /// <summary>Takes from the source which settings were chosen; assigning them to the copy marked them all.</summary>
    private static void CopyChoices(object source, object copy)
    {
        if (source.GetType() != copy.GetType()) return;
        foreach (var choice in ChoicesOf(copy.GetType()))
        {
            foreach (var (field, _) in choice.Marks) field.SetValue(copy, field.GetValue(source));
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, IReadOnlyList<RecordedChoice>> s_choices = new();

    /// <summary>The settings of an options type whose setters record that they were called.</summary>
    /// <remarks>
    /// They are found by giving each setting of new options the value it already has: a plain setting does not change
    /// then, and one that records the choice does. A new option of this kind is covered without being listed.
    /// </remarks>
    private static IReadOnlyList<RecordedChoice> ChoicesOf(Type type)
        => typeof(ModelOptions).IsAssignableFrom(type) ? s_choices.GetOrAdd(type, FindChoices) : Array.Empty<RecordedChoice>();

    private static IReadOnlyList<RecordedChoice> FindChoices(Type type)
    {
        var choices = new List<RecordedChoice>();
        object options = NewOptions(type);
        var fields = InstanceFields(type).Where(field => !field.IsInitOnly && field.Name.IndexOf(CacheOwnership, StringComparison.Ordinal) < 0 && IsSingleValue(field.FieldType)).ToList();
        foreach (var entry in CloneRegistry.GetPlan(type).Entries)
        {
            var before = new List<object?>();
            foreach (var field in fields) before.Add(field.GetValue(options));
            try
            {
                entry.Property.SetValue(options, entry.Property.GetValue(options));
            }
            catch (TargetInvocationException)
            {
                // New options can hold a value their setter rejects, such as a size that has to be given.
                continue;
            }

            var marks = new List<(FieldInfo Field, object? Untouched)>();
            for (int i = 0; i < fields.Count; i++)
            {
                if (!Equals(fields[i].GetValue(options), before[i])) marks.Add((fields[i], before[i]));
            }

            if (marks.Count > 0) choices.Add(new RecordedChoice(entry.Property, marks));
        }

        return choices;
    }

    private static object NewOptions(Type type)
    {
        try
        {
            if (CreateWithDefaults(type) is { } options) return options;
        }
        catch (TargetInvocationException)
        {
            // This constructor rejects its own defaults: an instance without values also has nothing chosen.
        }

#if NET8_0_OR_GREATER
        return System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(type);
#else
        return System.Runtime.Serialization.FormatterServices.GetUninitializedObject(type);
#endif
    }

    /// <summary>
    /// A copy shares its source's cache, so neither of the two may empty it as its own: this mark stays as the setter
    /// left it. It says who owns an object in memory, so a file does not hold it either.
    /// </summary>
    private const string CacheOwnership = nameof(Options.OptimizationAlgorithmOptions<double, double, double>.ModelCacheSuppliedByCaller);

    private static bool IsSingleValue(Type type)
    {
        var bare = Nullable.GetUnderlyingType(type) ?? type;
        return bare.IsPrimitive || bare.IsEnum || bare == typeof(string) || bare == typeof(decimal);
    }

    /// <summary>A setting whose setter records that it was called, and the fields that record it.</summary>
    private sealed class RecordedChoice
    {
        internal RecordedChoice(PropertyInfo property, IReadOnlyList<(FieldInfo Field, object? Untouched)> marks)
        {
            Property = property;
            Marks = marks;
            // A field that is null until the setting is chosen holds the chosen value itself.
            _marksHoldTheValue = marks.Any(mark => mark.Untouched is null
                && (Nullable.GetUnderlyingType(mark.Field.FieldType) ?? mark.Field.FieldType)
                    == (Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType));
        }

        private readonly bool _marksHoldTheValue;

        internal PropertyInfo Property { get; }

        internal IReadOnlyList<(FieldInfo Field, object? Untouched)> Marks { get; }

        internal bool IsUntouched(object options) => Marks.All(mark => Equals(mark.Field.GetValue(options), mark.Untouched));

        /// <summary>Makes the setting untouched again if it then still has the value that was assigned.</summary>
        internal void ForgetUnlessNeeded(object options, object? before)
        {
            object? assigned = Property.GetValue(options);
            if (!_marksHoldTheValue && !Equals(assigned, before)) return;
            var marked = Marks.Select(mark => mark.Field.GetValue(options)).ToList();
            foreach (var (field, untouched) in Marks) field.SetValue(options, untouched);
            if (Equals(Property.GetValue(options), assigned)) return;
            for (int i = 0; i < marked.Count; i++) Marks[i].Field.SetValue(options, marked[i]);
        }
    }

    /// <summary>
    /// Applies values in repeated passes until none remain or no pass makes progress.
    /// </summary>
    /// <param name="type">The type being cloned, for error messages.</param>
    /// <param name="clone">The instance being populated.</param>
    /// <param name="pending">The values to apply.</param>
    /// <exception cref="InvalidOperationException">
    /// Thrown when a pass assigns nothing and values remain, naming each stuck property.
    /// </exception>
    /// <remarks>
    /// <para>
    /// A setter may validate against ANOTHER property, which makes a single ordered pass unsound:
    /// <c>TabTransformerOptions.NumHeads</c> requires that it divide <c>EmbeddingDimension</c>, so
    /// assigning it before the dimension is carried checks it against the constructor default
    /// instead. No fixed order fixes this in general, since two properties can each constrain the
    /// other.
    /// </para>
    /// <para>
    /// Retrying works because the original object is internally consistent: some order satisfies
    /// every constraint, and repeating until nothing more succeeds finds one without the engine
    /// needing to know what the constraints are. A pass that assigns nothing while values remain is
    /// a genuine circular constraint rather than a missed ordering, and is reported as such.
    /// </para>
    /// </remarks>
    private static void Assign(Type type, object clone, List<(ClonePlanEntry Entry, object? Value)> pending)
        => AssignSettings(clone, () => AssignEach(type, clone, pending));

    private static void AssignEach(Type type, object clone, List<(ClonePlanEntry Entry, object? Value)> pending)
    {
        var failures = new Dictionary<string, string>(StringComparer.Ordinal);

        while (pending.Count > 0)
        {
            var remaining = new List<(ClonePlanEntry Entry, object? Value)>();
            failures.Clear();

            foreach (var (entry, value) in pending)
            {
                try
                {
                    entry.Property.SetValue(
                        clone,
                        entry.Copy == CloneCopyKind.Deep
                            ? Duplicate(value)
                            : DuplicateSubModel(value));
                }
                catch (TargetInvocationException ex)
                {
                    remaining.Add((entry, value));
                    failures[entry.Property.Name] =
                        ex.InnerException?.Message ?? ex.Message;
                }
            }

            if (remaining.Count == pending.Count)
            {
                throw new InvalidOperationException(
                    $"Cloning {type.Name} could not assign "
                    + string.Join(", ", failures.Select(f => $"{f.Key} ({f.Value})"))
                    + ". Each setter rejected a value the original already holds, and no assignment "
                    + "order satisfies them, so the constraints between these properties are "
                    + "circular.");
            }

            pending = remaining;
        }
    }

    /// <summary>
    /// Creates an instance without invoking configuration logic.
    /// </summary>
    /// <param name="type">The type to construct.</param>
    /// <returns>The new instance.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no argument-less construction exists.</exception>
    /// <remarks>
    /// A non-public parameterless constructor is accepted deliberately: a type may reasonably keep
    /// one private so that callers use a factory, and that is a statement about how the type should
    /// be *used*, not a reason a clone cannot reproduce it.
    /// </remarks>
    private static object Construct(Type type, ClonePlan plan, object source, bool asBuilt, ref bool replaced)
    {
        if (plan.ConstructorBindings.Count > 0)
            return ConstructFromBindings(type, plan, source, asBuilt, ref replaced);

        // A type with recorded constructor parameters is rebuilt by CALLING that constructor with
        // its carried configuration, not by allocating and assigning. That matters because a
        // constructor derives things from its arguments -- weight buffers sized from InputSize,
        // sub-layers built from a depth setting -- and re-deriving them is what keeps a clone
        // consistent. Copying those structures instead would carry a stale derived value forward.
        // The generator only records parameters when it proved every one is supplied by a member of
        // the type -- a property, or the private field the constructor stored it in -- so this cannot
        // be partially satisfied: either the constructor is a pure function of state the instance
        // still holds, or nothing was recorded and the parameterless path below applies.
        // Each recorded constructor is tried in order, and the first one the INSTANCE can actually
        // satisfy wins. "Satisfy" means no required parameter -- one with no default -- would receive
        // null. That is what distinguishes a model loaded from an ONNX file, which has its path
        // stored, from one trained natively, which does not: taking the widest constructor
        // unconditionally passed null for onnxModelPath and made 51 models throw on clone.
        var rejectedCandidates = new List<string>();
        TargetInvocationException? rejectedConfiguration = null;
        HashSet<Type>? requiredOptionTypes = null;

        foreach (var candidate in plan.ConstructorCandidates)
        {
            var arguments = new object?[candidate.Count];
            var readable = true;

            for (int i = 0; i < arguments.Length; i++)
            {
                // The sentinel means the generator found nothing storing this OPTIONAL parameter, so
                // the constructor's own default is what it gets -- the same value the hand-written
                // override left it at. Type.Missing is how reflection spells that.
                if (candidate[i] == UseDefault) { arguments[i] = Type.Missing; continue; }

                if (!TryReadMember(type, candidate[i], source, out arguments[i])) { readable = false; break; }
                arguments[i] = BuiltValue(arguments[i], asBuilt, ref replaced);

                // The constructor's own default optimizer: replayed, the copy would be built holding an optimizer
                // configured from the SOURCE's options and bound to the source's networks. Left unsupplied, the
                // copy's constructor builds its default from the copy's options, as a new model would.
                if (IsConstructorBuiltOptimizer(type, candidate[i], source, arguments[i]))
                {
                    arguments[i] = Type.Missing;
                    continue;
                }

                if (!IsSharedExternalEncoder(source, arguments[i]))
                {
                    arguments[i] = DuplicateConstructorArgument(arguments[i]);
                }
            }

            if (!readable) continue;
            if (requiredOptionTypes is not null
                && !requiredOptionTypes.All(required => arguments.Any(argument => argument is ModelOptions && required.IsInstanceOfType(argument))))
                continue;


            var withArgs = MatchConstructor(type, candidate, arguments);
            if (withArgs is null) continue;

            // OptionalParamBinding is what turns a Type.Missing slot into the declared default.
            // Without it the call throws, and it throws for every model with an unstored optional
            // parameter -- which is 307 of them.
            try
            {
                if (TryConstructWithDefaultLosses(type, candidate, source, withArgs, arguments) is { } withOwnLoss)
                    return withOwnLoss;
                return withArgs.Invoke(
                    BindingFlags.OptionalParamBinding, binder: null, arguments, culture: null);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is ArgumentException validation)
            {
                // A narrower candidate may still preserve the supplied options (for example when only an
                // empty auxiliary collection was rejected). Never fall back to a constructor that drops them.
                var configuredTypes = arguments.OfType<ModelOptions>().Select(options => options.GetType()).ToArray();
                if (configuredTypes.Length > 0)
                {
                    rejectedConfiguration ??= ex;
                    requiredOptionTypes ??= new HashSet<Type>(configuredTypes);
                }

                // Type compatibility is necessary but not sufficient to identify how an
                // instance was created. A serialization-only shell can hold an empty collection
                // that matches a public constructor's parameter type while that constructor
                // requires at least one element. That is a rejected candidate, not a reason to
                // stop before trying the narrower candidates or parameterless reconstruction.
                rejectedCandidates.Add(
                    $"[{string.Join(", ", candidate)}] -- {validation.GetType().Name}: {validation.Message}");
            }
        }

        if (rejectedConfiguration is not null)
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(rejectedConfiguration).Throw();

        var constructor = type.GetConstructor(
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance,
            binder: null,
            Type.EmptyTypes,
            modifiers: null);

        // A CONSTRUCTOR WHOSE PARAMETERS ARE ALL OPTIONAL IS A PARAMETERLESS ONE TO EVERY CALLER
        // BUT REFLECTION. Type.EmptyTypes matches only a true zero-parameter constructor, so a type
        // declaring `(options = null, regularization = null)` -- which most regressors do -- looked
        // to this fallback like it had no constructor at all, and the clone failed with a message
        // telling the reader to add one it already had. The loop above already binds this shape for
        // a recorded candidate; the fallback now agrees with it.
        if (constructor is null)
        {
            var withOptionalArguments = type
                .GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
                .FirstOrDefault(c => c.GetParameters().Length > 0
                    && c.GetParameters().All(p => p.IsOptional));

            if (withOptionalArguments is not null)
            {
                var defaults = new object?[withOptionalArguments.GetParameters().Length];
                for (int i = 0; i < defaults.Length; i++) defaults[i] = Type.Missing;

                return withOptionalArguments.Invoke(
                    BindingFlags.OptionalParamBinding, binder: null, defaults, culture: null);
            }
        }

        if (constructor is null)
        {
            // SAY WHAT ACTUALLY HAPPENED. This used to read "has no parameterless constructor. Add
            // one", which names a fix that is almost never the right one: reaching here usually means
            // the plan HAD a recorded constructor and this instance could not satisfy it, and adding
            // a parameterless constructor would paper over that by producing a default-configured
            // clone. The message cost a full investigation once; the candidates and the reason each
            // one declined are what a reader actually needs.
            var detail = plan.ConstructorCandidates.Count == 0
                ? "the clone plan recorded no constructor for it (see ADN0059)"
                : rejectedCandidates.Count > 0
                  ? "its recorded constructors rejected the stored configuration: "
                    + string.Join("; ", rejectedCandidates)
                : "none of its recorded constructors could be satisfied by this instance: "
                  + string.Join("; ", plan.ConstructorCandidates.Select(c => DescribeCandidate(type, c, source)));

            throw new InvalidOperationException(
                $"{type.Name} cannot be rebuilt: {detail}. It also has no parameterless constructor to "
                + "fall back on. Store each constructor argument in a member named after it so the "
                + "generator can replay the constructor.");
        }

        return constructor.Invoke(null);
    }

    /// <summary>
    /// Rebuilds a constructor argument that is itself a model or a layer.
    /// </summary>
    /// <param name="value">The argument value read from the source.</param>
    /// <returns>An independent configuration copy, or the value unchanged when it is not a model component.</returns>
    /// <remarks>
    /// <para>
    /// A constructor argument used to be handed straight across, which meant a rebuilt model SHARED
    /// its sub-modules with the one it was copied from. Rebuild the child through the same generated
    /// configuration plan as its owner. The owning base then restores learned state once through its
    /// parameter/state contract.
    /// </para>
    /// <para>
    /// Components that expose a configuration-only contract are rebuilt structurally first. Other
    /// materialized children use their public clone contract before falling back to generated
    /// reconstruction. This keeps layer-container reconstruction allocation-free while preserving
    /// data-dependent layouts for components whose structure cannot be replayed from configuration;
    /// the parent's state transfer remains the final authority.
    /// </para>
    /// <para>
    /// Matched on the library's own <c>ICloneable&lt;T&gt;</c> rather than a list of base types, so a
    /// consumer's own module is duplicated on the same terms as one of ours. Anything that does not
    /// declare itself cloneable -- options, primitives, a shared frozen resource -- is passed across
    /// untouched, exactly as before.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Copies a fitted model's learned state field by field into a configuration copy of it, deep-copying
    /// everything mutable so the two share nothing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For models whose learned state is not all carried by the flat parameter vector: shapes that exist only
    /// after fitting (a detector's weight matrices), the member models of an ensemble, and the training data a
    /// distance-based model keeps. A serialize-and-restore clone has no structure to pour those values into.
    /// </para>
    /// <para>
    /// Sub-models go through their clone contract, tensors, matrices and vectors through their own
    /// <c>Clone()</c>, and collections through the same deep-container policy as configuration. A
    /// <see cref="Random"/> is copied
    /// with its exact stream position (<c>ModelStateRegistry.CopyRandom</c>, the state the registry writes read back into a new generator): the state registry serializes a
    /// generator's state, so a copy that shared the original's generator drifted from it the moment either one
    /// drew a number, and a copy that kept a fresh one serialized differently from the start. Options and objects
    /// that carry no learned state - a lock, a delegate, a stateless collaborator with no clone - stay as the
    /// constructor built them. <c>[Scratch]</c> fields are skipped.
    /// This is what the shallow <c>MemberwiseClone</c> overrides removed in #2150 should have been.
    /// </para>
    /// </remarks>
    internal static void CopyFittedFields(object source, object destination)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (source.GetType() != destination.GetType())
            throw new ArgumentException("Source and destination must be the same runtime type.", nameof(destination));

        const BindingFlags Flags =
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly;

        // One duplicate per source object. Two fields that alias one object in the source - a cached
        // interface view of the model beside the model itself - must alias one duplicate in the copy, or
        // the copy trains one and predicts with the other.
        var copies = new Dictionary<object, object?>(ReferenceIdentityComparer.Instance);
        for (var type = source.GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            // ModelBase's own fields are per-instance bookkeeping - registries whose accessors close over the
            // instance that registered them, and their registered flags - not fitted state. Copying the flag
            // without the registry left a copy marked registered with nothing declared.
            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(ModelBase<,,>)) continue;

            foreach (var field in type.GetFields(Flags))
            {
                if (field.IsLiteral) continue;
                if (field.GetCustomAttributesData().Any(attribute => attribute.AttributeType.Name == "ScratchAttribute"))
                    continue;

                object? value = field.GetValue(source);
                object? copy;
                if (IsSharedExternalEncoder(source, value))
                {
                    copy = value;
                }
                else if (value is not null && !value.GetType().IsValueType && copies.TryGetValue(value, out object? existing))
                {
                    copy = existing;
                }
                else
                {
                    if (!TryCopyFittedValue(value, out copy)) continue;
                    if (value is not null && !value.GetType().IsValueType) copies[value] = copy;
                }

                if (copy is not null && !field.FieldType.IsInstanceOfType(copy)) continue;
                field.SetValue(destination, copy);
            }
        }
    }

    /// <summary>
    /// Returns true when <paramref name="value"/> is an external text encoder whose weights are not owned
    /// by <paramref name="source"/>, so in-memory cloning shares the encoder reference rather than duplicating it.
    /// </summary>
    private static bool IsSharedExternalEncoder(object source, object? value)
    {
        if (value is null || source is not INestedWeightOwner owner || owner.SavesWeightsOf(value))
            return false;

        foreach (var iface in value.GetType().GetInterfaces())
        {
            if (iface.IsGenericType && iface.GetGenericTypeDefinition() == typeof(AiDotNet.VisionLanguage.Interfaces.ITextEncoder<>))
                return true;
        }

        return false;
    }

    /// <summary>Compares by reference, so a duplicate is keyed on the object rather than on its value.</summary>
    private sealed class ReferenceIdentityComparer : IEqualityComparer<object>
    {
        public static readonly ReferenceIdentityComparer Instance = new ReferenceIdentityComparer();

        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);

        public int GetHashCode(object obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }

    private static bool TryCopyFittedValue(object? value, out object? copy)
    {
        copy = value;
        if (value is null || value is string) return true;
        if (value is Random random)
        {
            copy = ModelStateRegistry<double>.CopyRandom(random);
            return true;
        }

        if (value is ModelOptions || value is Delegate) return false;

        var type = value.GetType();
        if (type.IsValueType) return true;

        // With its fitted state: a pipeline's own Clone() returns an unfitted one, and other transformers have none.
        if (AiDotNet.Preprocessing.TransformerCopy.IsTransformer(type))
        {
            copy = AiDotNet.Preprocessing.TransformerCopy.Of(value);
            return true;
        }

        object? component = DuplicateSubModel(value);
        if (!ReferenceEquals(component, value))
        {
            copy = component;
            return true;
        }

        // COLLECTIONS ARE TESTED BEFORE THE Clone() PROBE, and that order is the whole point: every Array
        // carries a public parameterless Clone(), and Array.Clone() is SHALLOW. Probing first therefore
        // matched every array-typed field, handed back a copy still holding the source's own elements, and
        // left this branch unreachable for arrays. A Vector<T>[] of weights then aliased its source, so
        // meta-training a clone wrote straight through into the original. Duplicate -> CopyArray replaces
        // each element with DuplicateCollectionElement, which is the deep copy that was intended.
        if (value is Array || value is IDictionary || value is IList
            || (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(HashSet<>)))
        {
            copy = Duplicate(value);
            return true;
        }

        var clone = type.GetMethod("Clone", BindingFlags.Public | BindingFlags.Instance, binder: null, Type.EmptyTypes, modifiers: null);
        if (clone is not null && clone.ReturnType != typeof(void))
        {
            object? cloned = clone.Invoke(value, null);
            if (cloned is not null && type.IsInstanceOfType(cloned) && !ReferenceEquals(cloned, value))
            {
                copy = cloned;
                return true;
            }
        }

        // An enhancer that is not a model has no copy of its own. Shared, a fit of the copy would change the source's.
        if (AiDotNet.Preprocessing.TransformerCopy.IsAudioEnhancer(type))
        {
            copy = AiDotNet.Preprocessing.TransformerCopy.Of(value);
            return true;
        }

        return false;
    }

    private static object? DuplicateSubModel(object? value)
    {
        if (value is null) return null;

        // Options are mutable constructor blueprints. Passing the source instance straight into a
        // reconstructed model makes model.GetOptions() and clone.GetOptions() the same object, so
        // configuring either model after Clone silently reconfigures both. The options clone engine
        // is generated for every concrete ModelOptions type and copies inherited settings too.
        if (value is ModelOptions)
        {
            return CopyConfiguration(value);
        }

        // Mutable blueprints can own models/layers without being models themselves. Reusing such a
        // constructor argument makes the reconstructed parent share those owned objects before its
        // parameter state is even restored. Let the blueprint produce an independent structural
        // copy; parameter tensors remain the responsibility of the parent's copy-on-write path.
        // A failed configuration clone is not permission to return the mutable source object: the
        // constructor consumes that reference before any later copy-on-write preflight can reject
        // it. In particular, returning an owned NeuralNetworkArchitecture here either aliases its
        // layers or trips its second-owner guard. Preserve the failure at this value boundary.
        if (value is IConfigurationCloneable configuration)
        {
            return configuration.CloneConfiguration();
        }

        // #1993: a nested options object. The clone plan copies anything that is not an array or a
        // collection BY REFERENCE, so a configuration and its copy shared these and a mutation
        // through one was visible through the other. Measured: 16 options types own a settable
        // options-typed property, and 11 of them have no copy constructor to deep-copy it, so for
        // those the sharing was the whole behaviour. OnnxModelOptions had already been given this
        // treatment one type at a time by implementing IConfigurationCloneable; recursing here
        // covers every options type instead, including the plain classes that do not derive from
        // ModelOptions and so could not be fixed in a base.
        //
        // That also answers what #1993 asked: a copy constructor is NOT what makes a configuration
        // independent, because nothing on the clone path calls one. This path does.
        if (IsConfigurationOptions(value.GetType()))
        {
            return CopyConfiguration(value);
        }

        // Noise schedulers are mutable model components even though they are not IFullModel and do
        // not implement AiDotNet's ICloneable<T>. Passing one straight through a reconstructed
        // diffusion model makes the source and clone share Timesteps and solver history. Rebuild it
        // from its strongly typed Config and restore an independent copy of its checkpoint state,
        // matching the hand-written CloneScheduler helpers this engine replaces.
        var schedulerInterface = value.GetType().GetInterfaces().FirstOrDefault(i =>
            i.IsGenericType
            && i.GetGenericTypeDefinition().Name == "INoiseScheduler`1"
            && i.Namespace == "AiDotNet.Interfaces");
        if (schedulerInterface is not null)
        {
            object? schedulerCopy = DuplicateNoiseScheduler(value, schedulerInterface);
            if (schedulerCopy is not null) return schedulerCopy;
        }

        if (FindCloneContract(value.GetType())?.GetMethod("Clone", Type.EmptyTypes) is not { } clone)
            return value;

        // Preserve the child's materialized layout first. Configuration-only construction cannot
        // recover a width learned from data or a lazily-created sub-layer graph, and a later flat or
        // chunked restore has no shape information with which to repair it.
        try
        {
            object? cloned = clone.Invoke(value, null);
            if (cloned is not null)
            {
                EnsureSubModelManifestMatches(value, cloned);
                return cloned;
            }
        }
        catch (TargetInvocationException ex) when (
            ex.InnerException is InvalidOperationException invalid
            && invalid.Message.StartsWith(
                "Clone state transfer changed the parameter manifest",
                StringComparison.Ordinal))
        {
            // The child clone proved that neither copy-on-write nor its streaming fallback restored
            // an identical state surface. Falling back to a configuration shell here hides that
            // evidence and hands the parent a predictably broken child, so preserve the contract
            // failure and its layer/buffer diagnostic.
            throw invalid;
        }
        catch (TargetInvocationException)
        {
            // Fall through to generated structural reconstruction. This remains important for a
            // consumer clone implementation that cannot run before its parent has restored state.
        }

        // Generated configuration reconstruction is the compatibility fallback for cloneable
        // components whose public clone declined above.
        try
        {
            return CopyConfiguration(value);
        }
        catch (Exception ex) when (ex is InvalidOperationException
                                   or ArgumentException
                                   or NotSupportedException
                                   or MissingMethodException)
        {
            return value;
        }
    }

    private static void EnsureSubModelManifestMatches(object source, object clone)
    {
        if (source is not AiDotNet.Models.Parameters.IParameterManifestProvider sourceProvider
            || clone is not AiDotNet.Models.Parameters.IParameterManifestProvider cloneProvider)
            return;

        var sourceLayout = sourceProvider.ParameterLayout;
        var cloneLayout = cloneProvider.ParameterLayout;
        if (string.Equals(sourceLayout.DeclaredLayoutFingerprint,
                cloneLayout.DeclaredLayoutFingerprint,
                StringComparison.Ordinal))
            return;

        throw new InvalidOperationException(
            $"Cloning child component {source.GetType().Name} changed its parameter manifest: "
            + $"source declared/materialized={sourceLayout.ParameterCount?.ToString() ?? "?"}/"
            + $"{sourceLayout.MaterializedParameterCount}, clone="
            + $"{cloneLayout.ParameterCount?.ToString() ?? "?"}/{cloneLayout.MaterializedParameterCount}.");
    }

    /// <remarks>
    /// The copy is built with the scheduler's widest constructor whose first parameter takes the config, each further
    /// argument read from the member named after it (<c>shift</c>, <c>_shift</c> or <c>Shift</c>, as the generated
    /// clone plans bind constructor parameters) or left at its default when there is none (a sampler's <c>seed</c>).
    /// Init-only properties are copied too. Rebuilding from the config alone dropped every constructor-level setting:
    /// a FLUX-style flow-matching scheduler (dynamic shifting, shift bounds and rule, sigma grid) came back as a plain
    /// linear one, so every flow-matching model's clone sampled a different schedule from its source.
    /// </remarks>
    private static object? DuplicateNoiseScheduler(object source, Type schedulerInterface)
    {
        var configProperty = schedulerInterface.GetProperty("Config");
        object? config = configProperty?.GetValue(source);
        if (config is null) return null;

        var sourceType = source.GetType();
        object? copy = null;
        foreach (var constructor in sourceType
                     .GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
                     .Where(c => c.GetParameters() is { Length: > 0 } ps && ps[0].ParameterType.IsInstanceOfType(config))
                     .OrderByDescending(c => c.GetParameters().Length))
        {
            var arguments = SchedulerConstructorArguments(source, sourceType, constructor, config);
            if (arguments is null) continue;
            copy = constructor.Invoke(arguments);
            break;
        }
        if (copy is null) return null;

        CopyInitOnlyProperties(source, copy, sourceType);
        CopyRandomStreams(source, copy, sourceType);
        if (schedulerInterface.GetMethod("GetState", Type.EmptyTypes)?.Invoke(source, null)
            is Dictionary<string, object> sourceState)
        {
            var copiedState = new Dictionary<string, object>(sourceState.Count, StringComparer.Ordinal);
            foreach (var (name, stateValue) in sourceState)
                copiedState[name] = Duplicate(stateValue) ?? stateValue;

            schedulerInterface.GetMethod("LoadState", new[] { typeof(Dictionary<string, object>) })
                ?.Invoke(copy, new object[] { copiedState });
        }

        return copy;
    }

    /// <summary>
    /// The arguments for <paramref name="constructor"/>: the config, then each parameter's backing member value, or its
    /// default when no member carries it; null when a required parameter has neither.
    /// </summary>
    private static object?[]? SchedulerConstructorArguments(
        object source, Type sourceType, ConstructorInfo constructor, object config)
    {
        var parameters = constructor.GetParameters();
        var arguments = new object?[parameters.Length];
        arguments[0] = config;
        for (int i = 1; i < parameters.Length; i++)
        {
            var parameter = parameters[i];
            if (TryReadBackingMember(source, sourceType, parameter, out var value))
                arguments[i] = value;
            else if (parameter.HasDefaultValue)
                arguments[i] = parameter.DefaultValue;
            else
                return null;
        }
        return arguments;
    }

    private static bool TryReadBackingMember(object source, Type sourceType, ParameterInfo parameter, out object? value)
    {
        value = null;
        string name = parameter.Name ?? string.Empty;
        if (name.Length == 0) return false;
        var candidates = new[] { name, "_" + name, char.ToUpperInvariant(name[0]) + name.Substring(1) };
        const BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly;
        var targetType = Nullable.GetUnderlyingType(parameter.ParameterType) ?? parameter.ParameterType;
        for (var type = sourceType; type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var candidate in candidates)
            {
                if (type.GetField(candidate, flags) is { } field
                    && targetType.IsAssignableFrom(Nullable.GetUnderlyingType(field.FieldType) ?? field.FieldType))
                {
                    value = field.GetValue(source);
                    return true;
                }
                if (type.GetProperty(candidate, flags) is { GetMethod: not null } property
                    && property.GetIndexParameters().Length == 0
                    && targetType.IsAssignableFrom(Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType))
                {
                    value = property.GetValue(source);
                    return true;
                }
            }
        }
        return false;
    }

    /// <summary>Copies the init-only properties (construction-time settings such as a sigma grid) onto the copy.</summary>
    private static void CopyInitOnlyProperties(object source, object copy, Type sourceType)
    {
        const BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly;
        for (var type = sourceType; type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var property in type.GetProperties(flags))
            {
                var setter = property.SetMethod;
                if (setter is null || property.GetMethod is null || property.GetIndexParameters().Length != 0) continue;
                bool initOnly = setter.ReturnParameter.GetRequiredCustomModifiers()
                    .Any(modifier => modifier.FullName == "System.Runtime.CompilerServices.IsExternalInit");
                if (initOnly) property.SetValue(copy, property.GetValue(source));
            }
        }
    }

    /// <summary>
    /// Gives the copy an independent duplicate of each of the source's random streams, at the source's position.
    /// </summary>
    /// <remarks>
    /// A stochastic sampler's seed is consumed by its constructor and kept nowhere, so the copy is built with the
    /// parameter's default (unseeded) and its stream has to come from the source: a configured seed's reproducibility
    /// then survives the clone, and source and clone draw the same noise next without sharing one mutable stream.
    /// </remarks>
    private static void CopyRandomStreams(object source, object copy, Type sourceType)
    {
        const BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly;
        for (var type = sourceType; type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(flags))
            {
                if (typeof(Random).IsAssignableFrom(field.FieldType) && field.GetValue(source) is Random stream)
                    field.SetValue(copy, AiDotNet.NeuralNetworks.Layers.LayerCloning.CloneRandom(stream));
            }
        }
    }

    private static Type? FindCloneContract(Type type)
        => type.GetInterfaces().FirstOrDefault(i =>
            i.IsGenericType
            && i.GetGenericTypeDefinition().Name == "ICloneable`1"
            && i.Namespace == "AiDotNet.Interfaces");

    /// <summary>
    /// Carries a constructor argument without handing mutable model structure back to the new
    /// instance by reference. Model components use their public clone contract; mutable containers
    /// use the same deep-container policy as generated configuration properties.
    /// </summary>
    private static object? DuplicateConstructorArgument(object? value)
    {
        object? componentCopy = DuplicateSubModel(value);
        return ReferenceEquals(componentCopy, value) ? Duplicate(value) : componentCopy;
    }

    /// <summary>
    /// Whether a value is an options object, i.e. a configuration blueprint whose copy must be
    /// independent of the original (#1993).
    /// </summary>
    /// <remarks>
    /// The test is deliberately narrow: the type's name ends in <c>Options</c> and it is a plain
    /// mutable class the clone generator knows about. Widening it to "anything with a clone plan"
    /// would start deep-copying collaborators that are meant to be shared, and the model, layer
    /// and architecture cases are already handled by the branches above this one.
    /// </remarks>
    private static bool IsConfigurationOptions(Type type)
        => type.IsClass
        && !type.IsAbstract
        && type.Name.EndsWith("Options", StringComparison.Ordinal);

    private static object? Duplicate(object? value)
    {
        switch (value)
        {
            case null:
                return null;

            case Array array:
                return CopyArray(array);

            case IDictionary dictionary:
                return CopyDictionary(dictionary);

            case IList list:
                return CopyList(list);
        }

        // A set is neither IList nor IDictionary, so it is reached through its own Add.
        var type = value.GetType();
        if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(HashSet<>))
        {
            var copy = Activator.CreateInstance(type, value);
            if (copy is not null) return copy;
        }

        return value;
    }

    private static Array CopyArray(Array source)
    {
        var copy = (Array)source.Clone();
        if (source.Rank != 1) return copy;

        int lower = source.GetLowerBound(0);
        int upper = source.GetUpperBound(0);
        for (int i = lower; i <= upper; i++)
            copy.SetValue(DuplicateCollectionElement(source.GetValue(i)), i);
        return copy;
    }

    private static object CopyDictionary(IDictionary source)
    {
        Type sourceType = source.GetType();
        if (sourceType.GetConstructor(Type.EmptyTypes)?.Invoke(null) is IDictionary writable
            && !writable.IsReadOnly && !writable.IsFixedSize)
        {
            FillDictionary(source, writable);
            return writable;
        }

        Type? contract = FindGenericCollectionContract(sourceType, typeof(IDictionary<,>));
        if (contract is null)
            throw new NotSupportedException(
                $"Dictionary container {sourceType.Name} has no writable constructor or generic dictionary contract.");

        Type mutableType = typeof(Dictionary<,>).MakeGenericType(contract.GetGenericArguments());
        var mutable = (IDictionary)(Activator.CreateInstance(mutableType)
            ?? throw new MissingMethodException($"Cannot create mutable dictionary {mutableType.Name}."));
        FillDictionary(source, mutable);
        return WrapCopiedCollection(sourceType, mutable);
    }

    private static void FillDictionary(IDictionary source, IDictionary target)
    {
        foreach (DictionaryEntry entry in source)
        {
            target[entry.Key] = DuplicateCollectionElement(entry.Value);
        }
    }

    private static object CopyList(IList source)
    {
        Type sourceType = source.GetType();
        if (sourceType.GetConstructor(Type.EmptyTypes)?.Invoke(null) is IList writable
            && !writable.IsReadOnly && !writable.IsFixedSize)
        {
            FillList(source, writable);
            return writable;
        }

        Type? contract = FindGenericCollectionContract(sourceType, typeof(IList<>));
        if (contract is null)
            throw new NotSupportedException(
                $"List container {sourceType.Name} has no writable constructor or generic list contract.");

        Type mutableType = typeof(List<>).MakeGenericType(contract.GetGenericArguments());
        var mutable = (IList)(Activator.CreateInstance(mutableType)
            ?? throw new MissingMethodException($"Cannot create mutable list {mutableType.Name}."));
        FillList(source, mutable);
        return WrapCopiedCollection(sourceType, mutable);
    }

    private static void FillList(IList source, IList target)
    {
        foreach (var item in source)
        {
            target.Add(DuplicateCollectionElement(item));
        }
    }

    private static Type? FindGenericCollectionContract(Type type, Type genericDefinition)
    {
        if (type.IsGenericType && type.GetGenericTypeDefinition() == genericDefinition)
            return type;
        return type.GetInterfaces().FirstOrDefault(candidate =>
            candidate.IsGenericType && candidate.GetGenericTypeDefinition() == genericDefinition);
    }

    private static object WrapCopiedCollection(Type sourceType, object mutableCopy)
    {
        if (sourceType.IsInstanceOfType(mutableCopy)) return mutableCopy;

        ConstructorInfo? wrapper = sourceType.GetConstructors()
            .FirstOrDefault(constructor =>
            {
                ParameterInfo[] parameters = constructor.GetParameters();
                return parameters.Length == 1
                       && parameters[0].ParameterType.IsInstanceOfType(mutableCopy);
            });
        if (wrapper is not null) return wrapper.Invoke(new[] { mutableCopy });

        throw new NotSupportedException(
            $"Container {sourceType.Name} cannot be rebuilt from an independent mutable copy.");
    }

    /// <summary>
    /// Deep-copies a model/layer held directly in a mutable container. A small configuration
    /// wrapper whose properties hold model components is reconstructed from its clone plan too, so
    /// the container copy cannot retain live module references through one extra object hop.
    /// Ordinary data objects retain the established by-reference element semantics.
    /// </summary>
    private static object? DuplicateCollectionElement(object? value)
    {
        object? componentCopy = DuplicateSubModel(value);
        if (!ReferenceEquals(componentCopy, value)) return componentCopy;
        if (value is null || value is string || value.GetType().IsValueType) return value;

        var elementType = value.GetType();

        // A nested container - double[][], List<Vector<T>>[] - is duplicated as a container, which walks
        // its own elements through this same method. Without this the OUTER array was copied while every
        // inner array stayed shared.
        if (value is Array || value is IDictionary || value is IList
            || (elementType.IsGenericType && elementType.GetGenericTypeDefinition() == typeof(HashSet<>)))
        {
            return Duplicate(value);
        }

        // An element that can duplicate itself does so. Vector<T> and Matrix<T> carry a public
        // parameterless Clone() but do NOT implement AiDotNet.Interfaces.ICloneable<T>, so the
        // clone-contract probe below never matched them: a Vector<T>[] or List<Vector<T>> was copied as a
        // container of the ORIGINAL vectors, and training the copy wrote through into its original. That
        // is invisible to an equality check right after the copy and only shows up once one side trains,
        // which is exactly what the family clone test asserts.
        var clone = elementType.GetMethod(
            "Clone", BindingFlags.Public | BindingFlags.Instance, binder: null, Type.EmptyTypes, modifiers: null);
        if (clone is not null && clone.ReturnType != typeof(void))
        {
            object? cloned = clone.Invoke(value, null);
            if (cloned is not null && elementType.IsInstanceOfType(cloned) && !ReferenceEquals(cloned, value))
            {
                return cloned;
            }
        }

        var plan = CloneRegistry.GetPlan(elementType);
        bool ownsCloneableComponent = false;
        foreach (var entry in plan.Entries)
        {
            object? child = entry.Property.GetValue(value);
            if (child is ModelOptions || child is IConfigurationCloneable
                || (child is not null && FindCloneContract(child.GetType()) is not null))
            {
                ownsCloneableComponent = true;
                break;
            }
        }

        return ownsCloneableComponent ? CopyConfiguration(value) : value;
    }

    /// <summary>
    /// Reads the value a recorded constructor parameter was built from.
    /// </summary>
    /// <param name="type">The runtime type being rebuilt.</param>
    /// <param name="member">The member name the plan recorded.</param>
    /// <param name="source">The instance being cloned.</param>
    /// <param name="value">Receives the value, or null when no such member exists.</param>
    /// <returns><see langword="true"/> when the member was found and read.</returns>
    /// <remarks>
    /// Private fields are in scope. A constructor argument that is not also exposed as a property is
    /// the normal case for a model -- a diffusion model's U-Net lives in <c>_unet</c> and nowhere
    /// else -- and refusing to read it would mean the only rebuildable models are the ones that
    /// happen to re-expose everything they were built from.
    /// </remarks>
    /// <summary>Explains, for one recorded constructor, why this instance could not satisfy it.</summary>
    /// <param name="type">The type being rebuilt.</param>
    /// <param name="candidate">The recorded member names, in constructor-parameter order.</param>
    /// <param name="source">The instance being cloned.</param>
    /// <returns>A phrase naming the first member that blocked it.</returns>
    private static string DescribeCandidate(Type type, IReadOnlyList<string> candidate, object source)
    {
        var names = string.Join(", ", candidate);

        for (int i = 0; i < candidate.Count; i++)
        {
            if (candidate[i] == UseDefault) continue;

            object? value;
            try
            {
                if (!TryReadMember(type, candidate[i], source, out value))
                {
                    return $"[{names}] -- '{candidate[i]}' is not readable on this type";
                }
            }
            catch (Exception ex)
            {
                var inner = ex.InnerException ?? ex;
                return $"[{names}] -- reading '{candidate[i]}' threw {inner.GetType().Name}: {inner.Message}";
            }

            if (value is null)
            {
                return $"[{names}] -- '{candidate[i]}' is null on this instance";
            }
        }

        return $"[{names}] -- every member read, so the constructor could not be matched by name";
    }

    internal static bool TryReadMember(Type type, string member, object source, out object? value)
    {
        const BindingFlags Flags =
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;

        // Generated plans may name a value at one ownership boundary, for example
        // Generator.Architecture. Resolve each segment through the same inheritance-aware member
        // lookup used for direct constructor state; no arbitrary method invocation is involved.
        int separator = member.IndexOf('.');
        if (separator >= 0)
        {
            string owner = member.Substring(0, separator);
            string remainder = member.Substring(separator + 1);
            if (!TryReadMember(type, owner, source, out object? nested) || nested is null)
            {
                value = null;
                return false;
            }

            return TryReadMember(nested.GetType(), remainder, nested, out value);
        }

        for (var current = type; current is not null; current = current.BaseType)
        {
            var property = current.GetProperty(member, Flags | BindingFlags.DeclaredOnly);
            if (property is not null && property.CanRead)
            {
                value = property.GetValue(source);
                return true;
            }

            var field = current.GetField(member, Flags | BindingFlags.DeclaredOnly);
            if (field is not null)
            {
                value = field.GetValue(source);
                return true;
            }
        }

        value = null;
        return false;
    }

    /// <summary>
    /// Determines whether a constructor parameter and a recorded member name denote the same value.
    /// </summary>
    /// <param name="parameter">The constructor parameter's name.</param>
    /// <param name="member">The member name the plan recorded.</param>
    /// <returns><see langword="true"/> when they correspond.</returns>
    /// <remarks>
    /// The recorded name is the member that holds the value, which is usually the parameter with a
    /// leading underscore. Comparing the two raw would reject <c>_unet</c> against <c>unet</c> and
    /// silently drop back to demanding a parameterless constructor, so the underscore is stripped
    /// before comparing.
    /// </remarks>
    private static bool NamesTheSameValue(string? parameter, string member)
    {
        if (parameter is null) return false;

        // The sentinel stands for the parameter's own default, so it matches whatever it sits against.
        if (member == UseDefault) return true;

        var trimmed = member.StartsWith("_", StringComparison.Ordinal) ? member.Substring(1) : member;
        if (trimmed.IndexOf('.') >= 0)
        {
            trimmed = trimmed.Replace(".", string.Empty).Replace("_", string.Empty);
        }
        if (string.Equals(parameter, trimmed, StringComparison.OrdinalIgnoreCase)) return true;

        // THE SUFFIX RULE, because the generator uses it when it sources the member. FindByNameSuffix
        // accepts a member whose name ENDS with the parameter's -- BayesianRegression keeps its
        // options in _bayesOptions, AttentiveNAS keeps its searchSpace in _nasSearchSpace -- and
        // records it in the plan. Matching only on equality here made the engine reject a member the
        // generator had just certified, so the plan was right and the rebuild refused it: "every
        // member read, so the constructor could not be matched by name". Two rules for one question
        // is one rule too many; this is the same one.
        // Decoration at EITHER end, for the same reason: the generator now also sources a member
        // whose name STARTS with the parameter's (StackingClassifier keeps its `finalEstimator`
        // factory in _finalEstimatorFactory). Accepting only the suffix here would recreate exactly
        // the split this comment warns about, with the plan certifying a member the rebuild refuses.
        return trimmed.Length > parameter.Length
            && (trimmed.EndsWith(parameter, StringComparison.OrdinalIgnoreCase)
                || trimmed.StartsWith(parameter, StringComparison.OrdinalIgnoreCase));
    }

}
