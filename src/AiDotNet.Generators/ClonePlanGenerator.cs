using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace AiDotNet.Generators;

/// <summary>
/// Emits a compile-time clone plan for every cloneable type, so a clone carries the right members
/// without anyone hand-writing a copy constructor.
/// </summary>
/// <remarks>
/// <para>
/// The problem this removes: 464 of 594 options classes have no copy constructor, and 1802
/// hand-written clone paths exist across the library. Every one is a place a property can be
/// dropped silently, which is the defect behind the Tacotron2 and TimeBridge clone bugs and behind
/// the 71 copy constructors that omitted the inherited <c>ModelOptions.Seed</c>. Generating 464
/// more constructors would multiply that surface rather than remove it.
/// </para>
/// <para>
/// A <b>plan</b> is emitted rather than copy code because a Roslyn generator can only add members
/// to a <c>partial</c> type and none of the options classes are partial. Registering a plan leaves
/// every existing class untouched, and means a class written by a consumer works without them
/// declaring anything.
/// </para>
/// <para>
/// <b>What counts as configuration.</b> Everything publicly settable, unless provably otherwise.
/// Read-only, privately set, and computed properties are skipped because they are constructor-owned
/// or derived from what is carried, so re-deriving them keeps a clone consistent rather than merely
/// equal. Delegates and
/// interfaces are deliberately <i>kept</i>: activation functions, kernels and schedules arrive that
/// way and are genuine configuration, so excluding them by type shape would produce a clone that
/// behaves differently while looking correct.
/// </para>
/// <para>
/// <b>What is not configuration.</b> Learned parameters travel through
/// <c>GetParameters()</c>/<c>UpdateParameters(Vector&lt;T&gt;)</c>, which every layer implements and
/// which training exercises on every step; optimizer state travels through the optimizer's own
/// <c>Serialize</c>/<c>Deserialize</c>. Neither is inferred here, because inferring learned state
/// from a property's type would misread a <c>Tensor&lt;T&gt;</c> that is genuinely configuration --
/// a fixed prior or a mask.
/// </para>
/// </remarks>
[Generator]
public partial class ClonePlanGenerator : IIncrementalGenerator
{
    // Map entries per generated chunk method: 512 x ~38 bytes of IL stays far below the 64 KB tooling bound.
    private const int RegistrationMapChunkSize = 512;

    /// <summary>
    /// Stands in a recorded constructor for "pass this parameter's declared default".
    /// </summary>
    /// <remarks>
    /// Not a member name -- no C# member can be called this -- so it cannot collide with one. The
    /// same literal is spelled out in <c>CloneEngine</c>, which is in a different assembly and cannot
    /// reference this one; changing it here requires changing it there.
    /// </remarks>
    internal const string UseDefault = "=default";

    private const string NotConfiguration = "NotConfigurationAttribute";
    private const string ExternalResource = "ExternalResourceAttribute";

    /// <inheritdoc/>
    public void Initialize(IncrementalGeneratorInitializationContext context)
    {
        var candidates = context.SyntaxProvider.CreateSyntaxProvider(
                static (node, _) => node is ClassDeclarationSyntax { BaseList: not null } c
                    && !c.Modifiers.Any(m => m.ValueText == "abstract")
                    && !c.Modifiers.Any(m => m.ValueText == "static"),
                static (ctx, _) => (INamedTypeSymbol?)ctx.SemanticModel.GetDeclaredSymbol(ctx.Node))
            .Where(static symbol => IsCloneable(symbol));

        var collected = candidates.Collect();
        context.RegisterSourceOutput(collected, static (spc, types) => Execute(spc, types));
    }

    /// <summary>
    /// Determines whether a type participates in cloning.
    /// </summary>
    /// <param name="symbol">The candidate type.</param>
    /// <returns><see langword="true"/> when a plan should be emitted.</returns>
    /// <remarks>
    /// Membership is decided by the base chain rather than by a naming convention so that a
    /// consumer's own subclass is included automatically -- which is the point of the feature. A
    /// name-based rule would silently exclude anyone who named their class differently.
    /// </remarks>
    private static bool IsCloneable(INamedTypeSymbol? symbol)
    {
        // Roslyn normally supplies a symbol for a class declaration, but incomplete/error
        // compilations are valid generator inputs. Keep that nullable boundary explicit instead
        // of hiding it with null-forgiving syntax before this callback.
        if (symbol is null) return false;
        if (!IsNameableFromGeneratedCode(symbol)) return false;

        // Anything the library treats as a model. The base-name list below predates this and covers
        // options classes, whose root is not an interface; models are reached by interface instead so
        // that a family added later -- or a model written in a consumer's own assembly -- is included
        // without anyone editing this list. Every model family's root already declares IFullModel,
        // which is what makes it the membership test rather than a convention about class names.
        if (symbol.AllInterfaces.Any(i => i.Name == "IFullModel")) return true;

        for (var b = symbol.BaseType; b is not null; b = b.BaseType)
        {
            switch (b.Name)
            {
                case "ModelOptions":
                case "NeuralNetworkOptions":
                case "RegressionOptions":
                case "TimeSeriesRegressionOptions":
                case "RiskModelOptions":
                case "LayerBase":
                case "NeuralNetworkBase":
                    return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Determines whether generated code in the same assembly can name this type.
    /// </summary>
    /// <param name="symbol">The candidate type.</param>
    /// <returns><see langword="true"/> when <c>typeof(...)</c> would compile against it.</returns>
    /// <remarks>
    /// <para>
    /// A type nested inside another as <c>private</c> or <c>protected</c> is invisible outside its
    /// declaring type, so emitting <c>typeof(Outer.Inner)</c> produces CS0122 no matter how
    /// cloneable the type is. <c>STCConnectorLayer&lt;T&gt;.RegStageBlock</c> is exactly that: a
    /// nested helper deriving from <c>LayerBase</c>, matched by the base-chain rule and then
    /// unnameable.
    /// </para>
    /// <para>
    /// Every containing type is checked, not just the type itself: an accessible class nested in an
    /// inaccessible one is still unreachable. Internal is fine, since generated code lands in the
    /// same assembly.
    /// </para>
    /// <para>
    /// Such a type is not left without a clone — it falls back to the reflected plan at runtime,
    /// which reflection can reach precisely because it does not have to name the type in source.
    /// </para>
    /// </remarks>
    private static bool IsNameableFromGeneratedCode(INamedTypeSymbol symbol)
    {
        for (var current = symbol; current is not null; current = current.ContainingType)
        {
            if (current.DeclaredAccessibility is not (Accessibility.Public or Accessibility.Internal))
            {
                return false;
            }
        }

        return true;
    }

    private static void Execute(SourceProductionContext context, ImmutableArray<INamedTypeSymbol?> types)
    {
        // Deduplicate: a partial class surfaces once per syntax tree, and the same symbol reached
        // through different trees must not register two plans.
        var distinct = types
            .Where(t => t is not null)
            .Select(t => t)
            .GroupBy(t => (t ?? throw new System.InvalidOperationException("t is null where it is required.")).ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat))
            .Select(g => g.First())
            .OrderBy(t => (t ?? throw new System.InvalidOperationException("t is null where it is required.")).ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat), System.StringComparer.Ordinal)
            .ToList();

        var sb = new StringBuilder();
        sb.AppendLine("// <auto-generated/>");
        sb.AppendLine("#nullable enable");
        sb.AppendLine();
        sb.AppendLine("using System;");
        sb.AppendLine("using System.Collections.Generic;");
        sb.AppendLine("using System.Reflection;");
        sb.AppendLine("using AiDotNet.Models;");
        sb.AppendLine();
        sb.AppendLine("namespace AiDotNet.Generated;");
        sb.AppendLine();
        sb.AppendLine("/// <summary>");
        sb.AppendLine("/// Compile-time clone plans. Registered once, on first use of the clone registry.");
        sb.AppendLine("/// </summary>");
        sb.AppendLine("[global::System.CodeDom.Compiler.GeneratedCode(\"AiDotNet.Generators.ClonePlanGenerator\", \"1.0.0\")]");
        sb.AppendLine("internal static class CloneRegistrations");
        sb.AppendLine("{");
        sb.AppendLine("    private static bool _done;");
        sb.AppendLine();
        sb.AppendLine("    /// <summary>Registers every generated plan. Idempotent.</summary>");
        sb.AppendLine("    internal static void RegisterAll()");
        sb.AppendLine("    {");
        sb.AppendLine("        if (_done) return;");
        sb.AppendLine("        _done = true;");
        sb.AppendLine();

        var registrationMethods = new StringBuilder();
        var registrationMap = new List<string>();
        int registrationIndex = 0;
        foreach (var type in distinct)
        {
            ReportShadowedPlanMembers(context, (type ?? throw new System.InvalidOperationException("type is null where it is required.")));

            if (EmitRegistration(registrationMethods, type, registrationIndex))
            {
                sb.AppendLine($"        Register_{registrationIndex:D6}();");
                registrationMap.Add($"        map[\"{RuntimeFullName(type)}\"] = Register_{registrationIndex:D6};");
                registrationIndex++;
            }
        }

        sb.AppendLine("    }");
        sb.AppendLine();

        // Registering every plan binds every configuration property of every type by reflection: about 7 s on
        // the first clone in a process (BiLSTMCRF's construction clones its LSTM, so its census constructMs read
        // 4.1 s). The map lets the registry register only the type it was asked for. It is keyed on the runtime
        // full name, not typeof: a typeof key loads every one of the types just to build the map (3.9 s).
        sb.AppendLine("    private static Dictionary<string, Action>? _byType;");
        sb.AppendLine();
        sb.AppendLine("    /// <summary>Registers the plan generated for one type (the open definition of a generic), if any.</summary>");
        sb.AppendLine("    internal static bool TryRegister(Type type)");
        sb.AppendLine("    {");
        sb.AppendLine("        var definition = type.IsGenericType && !type.IsGenericTypeDefinition ? type.GetGenericTypeDefinition() : type;");
        sb.AppendLine("        if (definition.FullName is not { } name");
        sb.AppendLine("            || !(_byType ??= BuildRegistrationMap()).TryGetValue(name, out var register)) return false;");
        sb.AppendLine("        register();");
        sb.AppendLine("        return true;");
        sb.AppendLine("    }");
        sb.AppendLine();
        // One map entry is about 38 bytes of IL, so the ~3,700 entries are filled in chunks: as one method they came
        // to 139 KB, which makes coverage control-flow analysis pathological (and nears the JIT's own limits).
        int chunkCount = (registrationMap.Count + RegistrationMapChunkSize - 1) / RegistrationMapChunkSize;
        sb.AppendLine("    private static Dictionary<string, Action> BuildRegistrationMap()");
        sb.AppendLine("    {");
        sb.AppendLine($"        var map = new Dictionary<string, Action>({registrationIndex}, StringComparer.Ordinal);");
        for (int chunk = 0; chunk < chunkCount; chunk++)
            sb.AppendLine($"        AddRegistrations_{chunk:D3}(map);");
        sb.AppendLine("        return map;");
        sb.AppendLine("    }");
        sb.AppendLine();
        for (int chunk = 0; chunk < chunkCount; chunk++)
        {
            sb.AppendLine($"    private static void AddRegistrations_{chunk:D3}(Dictionary<string, Action> map)");
            sb.AppendLine("    {");
            int end = Math.Min(registrationMap.Count, (chunk + 1) * RegistrationMapChunkSize);
            for (int i = chunk * RegistrationMapChunkSize; i < end; i++) sb.AppendLine(registrationMap[i]);
            sb.AppendLine("    }");
            sb.AppendLine();
        }
        sb.Append(registrationMethods);
        sb.AppendLine("    /// <summary>");
        sb.AppendLine("    /// Binds one configuration property, skipping it if the shape changed since generation.");
        sb.AppendLine("    /// </summary>");
        sb.AppendLine("    /// <remarks>");
        sb.AppendLine("    /// A null result means the generated plan and the runtime type disagree, which the");
        sb.AppendLine("    /// analyzer is there to prevent. Skipping rather than throwing keeps a stale plan from");
        sb.AppendLine("    /// taking down an application that is otherwise working.");
        sb.AppendLine("    /// </remarks>");
        sb.AppendLine("    private static void Add(List<ClonePlanEntry> entries, Type owner, string name, CloneCopyKind kind)");
        sb.AppendLine("    {");
        sb.AppendLine("        var p = owner.GetProperty(name, BindingFlags.Public | BindingFlags.Instance);");
        sb.AppendLine("        if (p is not null && p.CanRead && p.SetMethod?.IsPublic == true) entries.Add(new ClonePlanEntry(p, kind));");
        sb.AppendLine("    }");
        EmitBindingMemberResolver(sb);
        sb.AppendLine("}");

        context.AddSource("CloneRegistrations.g.cs", sb.ToString());
    }

    private static bool EmitRegistration(StringBuilder sb, INamedTypeSymbol type, int registrationIndex)
    {
        var entries = CollectConfiguration(type);
        var sourceCandidates = CollectConstructorSources(
            type, type.AllInterfaces.Any(i => i.Name == "IFullModel"));
        var candidates = sourceCandidates?.Select(candidate =>
            candidate.Arguments.Select(argument => argument.MemberName).ToList()).ToList();
        var constructor = candidates is null || candidates.Count == 0 ? null : candidates[0];

        // A type with no settable configuration is still worth a plan when its constructor was
        // recorded. That is the normal shape of a model: the arguments it was built from live in
        // private fields, so the property scan finds nothing, and skipping it here is what left
        // every model without a plan and forced a hand-written CreateNewInstance.
        if (entries.Count == 0 && constructor is null) return false;

        // An open generic cannot be reified here; typeof(Foo<>) is the runtime handle the registry
        // keys on, and a closed instantiation resolves through it.
        var display = type.IsGenericType
            ? type.ConstructUnboundGenericType().ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)
            : type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);

        // Keep each plan in its own method. A single RegisterAll body containing every plan grew
        // beyond 1.1 MB of IL in the main assembly. Coverage and static-analysis tools construct a
        // control-flow graph before applying generated-code exclusions, so that monolith consumed
        // an entire CI shard budget even when the shard never cloned a model. Small generated
        // methods keep total work linear while RegisterAll remains the one idempotent entry point.
        sb.AppendLine($"    private static void Register_{registrationIndex:D6}()");
        sb.AppendLine("    {");
        sb.AppendLine($"        var t = typeof({display});");
        sb.AppendLine("        var e = new List<ClonePlanEntry>();");

        foreach (var (name, kind) in entries)
        {
            sb.AppendLine($"        Add(e, t, \"{name}\", CloneCopyKind.{kind});");
        }
        if (constructor is null)
        {
            sb.AppendLine("        CloneRegistry.Register(new ClonePlan(t, e));");
        }
        else
        {
            var names = string.Join(", ", constructor.Select(n => $"\"{n}\""));
            var all = string.Join(", ", (candidates ?? new List<List<string>>()).Select(c =>
                "new string[] { " + string.Join(", ", c.Select(n => $"\"{n}\"")) + " }"));
            string explicitBindings = sourceCandidates is not null && sourceCandidates.Any(candidate => HasShadowedSource(type, candidate))
                ? ", " + EmitConstructorBindings(type, sourceCandidates) : string.Empty;
            sb.AppendLine(
                $"        CloneRegistry.Register(new ClonePlan(t, e, new[] {{ {names} }}, "
                + $"new IReadOnlyList<string>[] {{ {all} }}{explicitBindings}));");
        }
        sb.AppendLine("    }");
        sb.AppendLine();
        return true;
    }

    /// <summary>
    /// The <c>Type.FullName</c> the runtime reports for a type's definition: namespace, containing types joined
    /// by '+', and metadata names carrying the generic arity (<c>Ns.Outer`1+Inner</c>).
    /// </summary>
    private static string RuntimeFullName(INamedTypeSymbol type)
    {
        var name = type.MetadataName;
        for (var outer = type.ContainingType; outer is not null; outer = outer.ContainingType)
            name = outer.MetadataName + "+" + name;
        var ns = type.ContainingNamespace;
        return ns is null || ns.IsGlobalNamespace ? name : ns.ToDisplayString() + "." + name;
    }

    /// <summary>
    /// Collects the configuration surface, walking the full inheritance chain.
    /// </summary>
    /// <param name="type">The type to inspect.</param>
    /// <returns>Property names paired with how each is carried, base first.</returns>
    /// <remarks>
    /// The chain is walked explicitly rather than read off the derived type alone. A
    /// declaration-only view is precisely what omitted <c>ModelOptions.Seed</c> from 71 hand-written
    /// copy constructors: the property is real and settable, but it is declared somewhere else.
    /// </remarks>
    private static List<(string Name, string Kind)> CollectConfiguration(INamedTypeSymbol type)
    {
        var result = new List<(string, string)>();
        var seen = new HashSet<string>(System.StringComparer.Ordinal);
        var chain = new List<INamedTypeSymbol>();

        for (var current = type; current is not null && current.SpecialType != SpecialType.System_Object; current = current.BaseType)
        {
            chain.Add(current);
        }

        chain.Reverse();

        foreach (var level in chain)
        {
            var properties = level.GetMembers()
                .OfType<IPropertySymbol>()
                .Where(p => p.DeclaredAccessibility == Accessibility.Public)
                .Where(p => !p.IsStatic && !p.IsIndexer)
                .Where(p => p.GetMethod is not null
                            && p.SetMethod?.DeclaredAccessibility == Accessibility.Public)
                .Where(p => !IsExcluded(p))
                .OrderBy(p => p.Name, System.StringComparer.Ordinal);

            foreach (var property in properties)
            {
                if (seen.Add(property.Name))
                {
                    result.Add((property.Name, CopyKindFor(property.Type)));
                }
            }
        }

        return result;
    }

    private static bool IsExcluded(IPropertySymbol property)
        => property.GetAttributes().Any(a =>
            a.AttributeClass?.Name is NotConfiguration or ExternalResource or "ScratchAttribute");

    /// <summary>
    /// Chooses how a value is carried: duplicated, or shared.
    /// </summary>
    /// <param name="type">The property type.</param>
    /// <returns>The <c>CloneCopyKind</c> member name.</returns>
    /// <remarks>
    /// Mutable containers are duplicated, because a bare assignment leaves the clone and the
    /// original writing through one buffer -- a difference invisible to a property-by-property
    /// equality check, which is why the generated tests also assert that mutating a clone cannot
    /// affect its original. Strings are shared: reference types, but immutable, so copying is waste.
    /// </remarks>
    private static string CopyKindFor(ITypeSymbol type)
    {
        if (type.SpecialType == SpecialType.System_String) return "ByReference";
        if (type.TypeKind == TypeKind.Array) return "Deep";

        if (type is INamedTypeSymbol { IsGenericType: true } named)
        {
            switch (named.ConstructedFrom.Name)
            {
                case "List":
                case "Dictionary":
                case "HashSet":
                case "IList":
                case "ICollection":
                    return "Deep";
            }
        }

        return "ByReference";
    }

    /// <summary>
    /// Records the constructor a clone should call, when calling one is the only way to rebuild.
    /// </summary>
    /// <param name="type">The type being planned.</param>
    /// <returns>
    /// The constructor's parameters, in order, named by the member that supplies each; or
    /// <see langword="null"/> when the type is rebuilt by allocating and assigning instead.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <b>Only when there is no parameterless constructor.</b> A type that can be allocated bare was
    /// already cloning correctly through assignment, and recording a constructor for it would change
    /// working behaviour for no gain. Models are the types this exists for: a diffusion model takes
    /// its scheduler and its noise predictor as arguments and offers no bare constructor at all, so
    /// before this the only way to rebuild one was to hand-write a <c>CreateNewInstance</c> override
    /// -- which is the 1147 overrides this removes.
    /// </para>
    /// <para>
    /// <b>Every parameter must map, or none are recorded.</b> A partially satisfiable constructor is
    /// worse than no constructor: it would compile, run, and quietly leave the unmapped arguments at
    /// their defaults, producing a clone that differs from its original in a way no property
    /// comparison detects. When the match fails the type keeps the assignment path and, if it has no
    /// bare constructor either, <c>CloneEngine</c> says so by name at runtime rather than guessing.
    /// </para>
    /// <para>
    /// <b>Candidates are ordered widest first, and chosen at run time.</b> A constructor derives
    /// things from its arguments -- buffers sized from a layer count, sub-models built from a depth
    /// setting -- so re-deriving from more state is better. But which constructor applies depends on
    /// the instance: a model built natively has no ONNX path stored, and rebuilding it through the
    /// wider ONNX constructor passes null and throws. <c>CloneEngine</c> makes that choice.
    /// </para>
    /// </remarks>
    internal static List<string>? CollectConstructorParameters(INamedTypeSymbol type, bool isModel)
    {
        var candidates = CollectConstructorCandidates(type, isModel);
        return candidates is null || candidates.Count == 0 ? null : candidates[0];
    }

    /// <summary>
    /// Records every constructor a clone could call, widest first.
    /// </summary>
    /// <param name="type">The type being planned.</param>
    /// <param name="isModel">Whether the library treats this type as a model.</param>
    /// <returns>One entry per satisfiable constructor, or <see langword="null"/> when none is.</returns>
    internal static List<List<string>>? CollectConstructorCandidates(INamedTypeSymbol type, bool isModel)
        => CollectConstructorSources(type, isModel)?.Select(candidate =>
            candidate.Arguments.Select(argument => argument.MemberName).ToList()).ToList();

    private static List<ConstructorSourceCandidate>? CollectConstructorSources(INamedTypeSymbol type, bool isModel)
    {
        var constructors = type.InstanceConstructors
            .Where(c => c.DeclaredAccessibility is Accessibility.Public or Accessibility.Internal)
            .Where(c => !c.IsStatic)
            .Where(c => c.Parameters.Length > 0)
            .ToList();

        if (constructors.Count == 0) return null;

        // A type that can be allocated bare kept working through assignment, so leave it alone --
        // unless it is a model, whose configuration lives in fields that assignment cannot reach.
        if (!isModel && type.InstanceConstructors.Any(c => c.Parameters.Length == 0)) return null;

        // EVERY satisfiable constructor is recorded, widest first -- not just the widest.
        //
        // Recording only the widest was wrong, and the sweep proved it: 51 models failed to clone
        // with "onnxModelPath cannot be null". Those models take a model path in one constructor and
        // an optimizer in another, the ONNX one is wider, and a natively-built instance has no path
        // stored -- so rebuilding it through the widest constructor passed null and threw. Which
        // constructor applies is a property of the INSTANCE, and nothing known here can decide it.
        //
        // Width still orders the candidates, because a narrower overload usually forwards to the
        // wider one with defaults filled in and re-deriving from more state is better. CloneEngine
        // walks them in this order and takes the first whose required arguments the instance holds.
        //
        // The exception is an overload that builds the configuration object itself, out of a few loose values
        // (`PointNetPlusPlus(numClasses, samplingRates, ...) : this(new Options { NumClasses = numClasses, ... })`).
        // It can be the widest and still carry the least: every setting without a parameter of its own (learning
        // rate, seed, dropout) goes back to its default in the copy. It is tried after the ones that take the object.
        var candidates = new List<ConstructorSourceCandidate>();

        foreach (var constructor in constructors.OrderBy(c => BuildsForwardedConfiguration(c) || ForwardsNewOptions(type, c) ? 1 : 0)
                     .ThenByDescending(c => c.Parameters.Length))
        {
            var mapped = new ConstructorArgumentSource?[constructor.Parameters.Length];
            var satisfied = true;

            // RESOLVE BY ELIMINATION, IN TWO PASSES. A parameter named after a member takes it
            // first; only then does the type fallback run, and it ignores anything already spoken
            // for. Resolving each parameter in isolation made a constructor with two arguments of
            // one type unresolvable even when only one was ambiguous: a self-supervised method
            // takes a studentProjector and a teacherProjector, the teacher matches the base's
            // TeacherProjector by name, and the student -- which is the only projector left -- was
            // still refused as "not unique" because the claimed member was counted against it.
            for (int i = 0; i < constructor.Parameters.Length; i++)
            {
                // ref/out cannot be reproduced from reading a stored value.
                if (constructor.Parameters[i].RefKind != RefKind.None) { satisfied = false; break; }

                var direct = FindDirectConstructorAssignment(type, constructor, constructor.Parameters[i]);
                var nested = direct is null ? FindNestedSource(type, constructor.Parameters[i]) : null;
                var named = direct is null && nested is null ? FindSourceMember(type, constructor.Parameters[i]) : null;
                mapped[i] = direct is not null ? new ConstructorArgumentSource(new[] { direct })
                    : nested is not null ? new ConstructorArgumentSource(nested)
                    : named is not null ? new ConstructorArgumentSource(new[] { named }) : null;
            }

            var claimed = new HashSet<string>(System.StringComparer.Ordinal);
            foreach (var already in mapped)
            {
                if (already is not null) claimed.Add(already.MemberName);
            }

            for (int i = 0; satisfied && i < constructor.Parameters.Length; i++)
            {
                if (mapped[i] is not null) continue;

                var parameter = constructor.Parameters[i];

                // Ignoring claimed members is a PREFERENCE, not a rule. Two parameters may legitimately
                // read the same member, and banning it outright took the GAN family's resolutions away:
                // a parameter that used to source a member by type now found it spoken for and refused
                // the whole constructor. Falling back to the unrestricted search makes this strictly
                // additive -- it can only resolve parameters that were unresolvable before.
                var member = FindUniqueByType(type, parameter, claimed)
                    ?? FindUniqueByType(type, parameter, NothingClaimed)
                    ?? FollowBaseInitializer(type, constructor, parameter);

                if (member is null)
                {
                    // An OPTIONAL parameter nothing stores gets its declared default. That is not a
                    // concession -- it is exactly what the hand-written override did: `new Foo(_options)`
                    // left every unstored argument at its default too. 240 models are blocked on a
                    // `seed` and 67 on a `maxGradNorm` that is passed to an initializer and never kept,
                    // and refusing them bought nothing, because there is no value to preserve. A
                    // REQUIRED parameter still refuses: onnxModelPath is required, which is what keeps
                    // an ONNX model from being rebuilt as a native one.
                    if (!parameter.IsOptional) { satisfied = false; break; }

                    mapped[i] = ConstructorArgumentSource.Default;
                    continue;
                }

                mapped[i] = new ConstructorArgumentSource(new[] { member });
                claimed.Add(member.Name);
            }

            if (!satisfied) continue;

            var resolved = new List<ConstructorArgumentSource>(mapped.Length);
            foreach (var member in mapped)
            {
                // Only reachable with every slot decided: pass one leaves a name or null, and pass
                // two replaces every remaining null with a member or the default sentinel, or the
                // constructor was abandoned above.
                resolved.Add(member ?? ConstructorArgumentSource.Default);
            }

            candidates.Add(new ConstructorSourceCandidate(constructor, resolved));
        }

        return candidates.Count == 0 ? null : candidates;
    }

    /// <summary>
    /// Whether a constructor forwards to another one an object it creates from its own parameters, as in
    /// <c>: this(new Options { Width = width })</c>. A copy of one parameter, <c>new Options(options)</c>, carries
    /// all of it and does not count.
    /// </summary>
    private static bool BuildsForwardedConfiguration(IMethodSymbol constructor)
    {
        foreach (var syntaxReference in constructor.DeclaringSyntaxReferences)
        {
            if (syntaxReference.GetSyntax() is not ConstructorDeclarationSyntax { Initializer: { } initializer }
                || !initializer.ThisOrBaseKeyword.IsKind(SyntaxKind.ThisKeyword))
                continue;

            foreach (var argument in initializer.ArgumentList.Arguments)
            {
                if (argument.Expression is BaseObjectCreationExpressionSyntax { Initializer: { } members } created
                    && !CopiesOptionsParameter(constructor, created)
                    && members.DescendantNodes().OfType<IdentifierNameSyntax>().Any(name =>
                        !(name.Parent is AssignmentExpressionSyntax assignment && assignment.Left == name)
                        && constructor.Parameters.Any(parameter => parameter.Name == name.Identifier.ValueText)))
                    return true;
            }
        }

        return false;
    }

    private static readonly DiagnosticDescriptor ShadowedPlanMemberDescriptor = new DiagnosticDescriptor(
        id: "ADNCLONE001",
        title: "A clone plan records a member name that is shadowed with a different type",
        messageFormat: "'{0}' declares '{1}', shadowing a member of the same name on '{2}' that holds "
                       + "a different type. A clone plan addresses members by bare name and the runtime "
                       + "read takes the first declaration walking up from the derived type, so a plan "
                       + "that meant the base's member silently receives the derived one, its "
                       + "constructor candidate fails its type check, and the clone is rebuilt from "
                       + "constructor defaults instead of the values it was given. Rename the derived "
                       + "member.",
        category: "AiDotNet.ClonePlan",
        // WARNING, NOT ERROR. The three models this was written for are fixed, but how many other
        // types shadow a base member with a differing type is not known until a full build reports
        // it, and erroring first would redden the build on models nobody has looked at yet. The flip
        // to Error is the point of the rule once that backlog is known to be empty.
        defaultSeverity: DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    /// <summary>
    /// Reports every bare member name a plan would record for <paramref name="type"/> that is
    /// ambiguous across the inheritance chain.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A plan addresses members by BARE NAME, and <c>CloneEngine.TryReadMember</c> resolves one by
    /// walking <c>type -&gt; BaseType</c> and taking the FIRST declaration. A derived member that
    /// shadows a base member of the same name therefore wins silently, whatever the plan intended.
    /// </para>
    /// <para>
    /// MGIE, EmuEdit and SmartEdit each declared their own <c>_options</c> beside
    /// <c>DiffusionModelBase</c>'s <c>DiffusionModelOptions&lt;T&gt; _options</c>. The type search
    /// correctly matched the BASE field for the <c>diffusionOptions</c> parameter and recorded
    /// "_options", but the runtime read returned the DERIVED options. The only recorded candidate
    /// then failed its type check and the clone was rebuilt from constructor defaults - a
    /// 320-channel U-Net in place of the one it was handed, 711,458,851 parameters against the
    /// source's 29,315,931.
    /// </para>
    /// <para>
    /// REPORT ONLY, deliberately. <c>CloneAutomationAnalyzer</c> reads
    /// <see cref="CollectConstructorParameters"/> as a null/non-null predicate, so changing what the
    /// resolver RETURNS would move that analyzer's diagnostics too. Refusing the candidate would
    /// also be worse than useless here: the shadowed name is legitimately right for one of the two
    /// parameters, so dropping it leaves the type with no candidate at all and the clone rebuilds
    /// from defaults anyway - the same bug by another route.
    /// </para>
    /// </remarks>
    private static void ReportShadowedPlanMembers(SourceProductionContext context, INamedTypeSymbol type)
    {
        var candidates = CollectConstructorCandidates(
            type, type.AllInterfaces.Any(i => i.Name == "IFullModel"));
        if (candidates is null) return;

        var reported = new HashSet<string>(System.StringComparer.Ordinal);
        foreach (var candidate in candidates)
        {
            foreach (var member in candidate)
            {
                // UseDefault is a sentinel, not a member, and a dotted owner.member form is already
                // qualified enough for TryReadMember to resolve it unambiguously.
                if (string.Equals(member, UseDefault, System.StringComparison.Ordinal)) continue;
                if (member.IndexOf('.') >= 0) continue;
                if (!reported.Add(member)) continue;

                // RECORDED TWICE IS THE WHOLE FAULT. A shadowed name read once is read correctly: the
                // first declaration walking up from the derived type is the one the resolver meant, so
                // nothing is lost. It only goes wrong when TWO parameters resolve to the same bare
                // name and they cannot both be right - MGIE recorded "_options" for its own
                // MGIEOptions parameter AND for the base's DiffusionModelOptions<T> parameter, and one
                // of the two was always going to receive the other's value.
                //
                // Without this condition the rule reported 32 types (BigGAN over
                // GenerativeAdversarialNetwork, the embedding networks over TransformerEmbeddingNetwork,
                // the PINNs, Tacotron2) whose shadowing is real but inert: not one of them has a
                // recorded constructor candidate, so no plan ever addresses the name and there is
                // nothing to corrupt. Reporting a hazard that cannot fire is how a rule gets
                // suppressed wholesale instead of fixed.
                int timesRecorded = 0;
                foreach (var other in candidate)
                {
                    if (string.Equals(other, member, System.StringComparison.Ordinal)) timesRecorded++;
                }

                if (timesRecorded < 2) continue;

                if (FindShadowedDeclaration(type, member) is not INamedTypeSymbol shadowed) continue;

                context.ReportDiagnostic(Diagnostic.Create(
                    ShadowedPlanMemberDescriptor,
                    type.Locations.FirstOrDefault() ?? Location.None,
                    type.Name, member, shadowed.Name));
            }
        }
    }

    /// <summary>
    /// The base type that redeclares <paramref name="memberName"/> with a type UNRELATED to the
    /// derived one, or <see langword="null"/> when the name is safe.
    /// </summary>
    /// <remarks>
    /// <para>
    /// DIFFERENT IS NOT ENOUGH, and flagging mere difference is why the first version of this rule
    /// reported 94 sites and broke the build. Narrowing a redeclared member to a more-derived type is
    /// the library's normal idiom - AdaBoostClassifier over ClassifierBase.Options, ElasticNetRegression
    /// over RegressionBase.Options, BigGAN over GenerativeAdversarialNetwork._options, ColBERT over
    /// TransformerEmbeddingNetwork._options, 94 in all - and it is harmless precisely because the
    /// derived value still satisfies a parameter typed as the base. <see cref="IsCarriedAs"/> is the
    /// same predicate the resolver uses to decide a member can supply a parameter, so asking it in
    /// BOTH directions is what separates the idiom from the fault.
    /// </para>
    /// <para>
    /// MGIE's <c>MGIEOptions</c> against <c>DiffusionModelBase</c>'s
    /// <c>DiffusionModelOptions&lt;T&gt;</c> is neither: two unrelated types sharing one name, so
    /// whichever the runtime read returns first is wrong for one of the two parameters that recorded
    /// it. That is the only shape worth a diagnostic.
    /// </para>
    /// </remarks>
    private static INamedTypeSymbol? FindShadowedDeclaration(INamedTypeSymbol type, string memberName)
    {
        ITypeSymbol? first = null;

        for (var current = type; current is not null; current = current.BaseType)
        {
            foreach (var member in current.GetMembers(memberName))
            {
                ITypeSymbol? memberType = member switch
                {
                    IPropertySymbol { IsStatic: false, IsIndexer: false } property => property.Type,
                    IFieldSymbol { IsStatic: false, IsConst: false } field => field.Type,
                    _ => null,
                };

                if (memberType is null) continue;

                if (first is null)
                {
                    first = memberType;
                    continue;
                }

                // Asked in BOTH directions on purpose. IsCarriedAs already accepts a derived/base
                // pair either way round, so one call would very nearly do; spelling out both makes
                // the intent - "neither declaration can stand in for the other" - survive any later
                // narrowing of that predicate, and costs nothing at generation time.
                if (!IsCarriedAs(first, memberType) && !IsCarriedAs(memberType, first))
                {
                    return current;
                }
            }
        }

        return null;
    }

    /// <summary>
    /// Finds a member that the selected constructor directly assigns from a parameter, even when
    /// their names intentionally differ (for example <c>ImageSize = imageWidth</c>).
    /// </summary>
    /// <remarks>
    /// This is stronger evidence than a naming heuristic: it reads the constructor's actual storage
    /// operation. Only a direct parameter RHS is accepted. Derived expressions remain unresolved so
    /// the generator cannot mistake a computed runtime value for the original argument.
    /// </remarks>
    private static ISymbol? FindDirectConstructorAssignment(
        INamedTypeSymbol type,
        IMethodSymbol constructor,
        IParameterSymbol parameter,
        int depth = 0)
    {
        ISymbol? found = null;
        foreach (var syntaxReference in constructor.DeclaringSyntaxReferences)
        {
            if (syntaxReference.GetSyntax() is not ConstructorDeclarationSyntax declaration)
                continue;

            foreach (var assignment in declaration.DescendantNodes().OfType<AssignmentExpressionSyntax>())
            {
                // Optional constructor arguments are normally stored through
                // `member = parameter ?? new DefaultOptions()`. That is still direct storage of the
                // effective constructor configuration: after construction the member is the only
                // authoritative value, and replaying it reproduces both the explicit and default
                // cases. Requiring a bare identifier dropped exactly these option members and let a
                // same-named base property win later by heuristic.
                if (!CarriesParameter(assignment.Right, parameter.Name)) continue;

                string? memberName = assignment.Left switch
                {
                    IdentifierNameSyntax identifier => identifier.Identifier.ValueText,
                    MemberAccessExpressionSyntax
                    {
                        Expression: ThisExpressionSyntax,
                        Name: SimpleNameSyntax name
                    } => name.Identifier.ValueText,
                    _ => null,
                };
                if (memberName is null) continue;

                ISymbol? readableMember = null;
                for (var current = type; current is not null && readableMember is null; current = current.BaseType)
                {
                    readableMember = current.GetMembers(memberName).FirstOrDefault(member => member switch
                    {
                        IPropertySymbol { IsStatic: false, IsIndexer: false } property
                            when property.GetMethod is not null
                                 && IsCloneConstructionSource(property)
                                 && IsCarriedAs(property.Type, parameter.Type) => true,
                        IFieldSymbol { IsStatic: false, IsConst: false } field
                            when IsCloneConstructionSource(field)
                                 && IsCarriedAs(field.Type, parameter.Type) => true,
                        _ => false,
                    });
                }
                if (readableMember is null) continue;

                if (found is not null
                    && !SymbolEqualityComparer.Default.Equals(found, readableMember))
                    return null;
                found = readableMember;
            }
        }

        return found ?? FollowThisInitializer(type, constructor, parameter, depth);
    }

    /// <summary>
    /// Resolves a parameter that this constructor forwards to another one with <c>: this(...)</c>.
    /// </summary>
    /// <remarks>
    /// An overload that forwards stores nothing itself, so the search above finds no assignment and
    /// the parameter falls through to the by-name and by-type heuristics. Those accept a member
    /// holding the value MORE GENERALLY -- a model's own <c>MGIEOptions options</c> matching the
    /// base's <c>ModelOptions Options</c> property -- and at runtime that member is not an instance
    /// of the parameter type, so CloneEngine rejects the candidate. With every candidate rejected
    /// the model is rebuilt from constructor defaults and silently comes back at default size.
    /// Following the delegation finds the field the target constructor actually stores.
    /// </remarks>
    private static ISymbol? FollowThisInitializer(
        INamedTypeSymbol type,
        IMethodSymbol constructor,
        IParameterSymbol parameter,
        int depth)
    {
        // Forwarding chains are short by construction; the bound only guards against a cycle in
        // source Roslyn has already reported on separately.
        if (depth >= 4) return null;

        foreach (var syntaxReference in constructor.DeclaringSyntaxReferences)
        {
            if (syntaxReference.GetSyntax() is not ConstructorDeclarationSyntax declaration
                || declaration.Initializer is not ConstructorInitializerSyntax initializer
                || !initializer.ThisOrBaseKeyword.IsKind(SyntaxKind.ThisKeyword))
                continue;

            var arguments = initializer.ArgumentList.Arguments;
            for (int i = 0; i < arguments.Count; i++)
            {
                if (!CarriesParameter(arguments[i].Expression, parameter.Name)) continue;

                var target = FindDelegationTarget(type, constructor, arguments);
                if (target is null) return null;

                var targetParameter = arguments[i].NameColon is NameColonSyntax nameColon
                    ? target.Parameters.FirstOrDefault(candidate => string.Equals(
                        candidate.Name, nameColon.Name.Identifier.ValueText, System.StringComparison.Ordinal))
                    : i < target.Parameters.Length ? target.Parameters[i] : null;
                if (targetParameter is null) return null;

                var resolved = FindDirectConstructorAssignment(type, target, targetParameter, depth + 1);
                // The forwarded value must still be carried as THIS parameter's type: an overload is
                // free to widen or substitute what it passes on.
                ITypeSymbol? storedType = resolved switch
                {
                    IPropertySymbol property => property.Type,
                    IFieldSymbol field => field.Type,
                    _ => null,
                };
                return storedType is not null && IsCarriedAs(storedType, parameter.Type) ? resolved : null;
            }
        }

        return null;
    }

    /// <summary>
    /// Resolves a parameter this constructor hands to its base constructor with <c>: base(...)</c>, which stores it under a
    /// name of its own.
    /// </summary>
    /// <remarks>
    /// Tried only for a parameter that nothing else resolves, which would otherwise take its declared default in a copy.
    /// CosyVoice 3 passes the caller's optimizer to CosyVoiceBase, which keeps it in <c>_suppliedOptimizer</c>: no name
    /// matched it, so a copy was built without the caller's optimizer and trained with the paper's, where the source and a
    /// loaded model trained with the caller's.
    /// </remarks>
    private static ISymbol? FollowBaseInitializer(INamedTypeSymbol type, IMethodSymbol constructor, IParameterSymbol parameter)
    {
        if (type.BaseType is not { } baseType) return null;
        foreach (var syntaxReference in constructor.DeclaringSyntaxReferences)
        {
            if (syntaxReference.GetSyntax() is not ConstructorDeclarationSyntax declaration
                || declaration.Initializer is not ConstructorInitializerSyntax initializer
                || !initializer.ThisOrBaseKeyword.IsKind(SyntaxKind.BaseKeyword))
                continue;

            var arguments = initializer.ArgumentList.Arguments;
            for (int i = 0; i < arguments.Count; i++)
            {
                // Only the bare parameter: a base given something computed from it stores that, not the caller's value.
                if (arguments[i].Expression is not IdentifierNameSyntax identifier
                    || !string.Equals(identifier.Identifier.ValueText, parameter.Name, System.StringComparison.Ordinal))
                    continue;

                IMethodSymbol? target = null;
                foreach (var candidate in baseType.InstanceConstructors)
                {
                    if (candidate.Parameters.Length < arguments.Count
                        || candidate.Parameters.Count(p => !p.IsOptional) > arguments.Count)
                        continue;
                    bool compatible = true;
                    for (int j = 0; compatible && j < arguments.Count; j++)
                    {
                        if (arguments[j].NameColon is not null
                            || arguments[j].Expression is not IdentifierNameSyntax passed) continue;
                        var source = constructor.Parameters.FirstOrDefault(
                            p => string.Equals(p.Name, passed.Identifier.ValueText, System.StringComparison.Ordinal));
                        if (source is null) continue;
                        compatible = IsCarriedAs(source.Type, candidate.Parameters[j].Type)
                            || IsCarriedAs(candidate.Parameters[j].Type, source.Type);
                    }

                    if (!compatible) continue;
                    if (target is not null) return null;
                    target = candidate;
                }

                if (target is null) return null;
                var targetParameter = arguments[i].NameColon is NameColonSyntax nameColon
                    ? target.Parameters.FirstOrDefault(candidate => string.Equals(
                        candidate.Name, nameColon.Name.Identifier.ValueText, System.StringComparison.Ordinal))
                    : i < target.Parameters.Length ? target.Parameters[i] : null;
                if (targetParameter is null || !IsCarriedAs(targetParameter.Type, parameter.Type)) return null;

                var resolved = FindDirectConstructorAssignment(baseType, target, targetParameter);
                ITypeSymbol? storedType = resolved switch
                {
                    IPropertySymbol property => property.Type,
                    IFieldSymbol field => field.Type,
                    _ => null,
                };
                return storedType is not null && IsCarriedAs(storedType, parameter.Type) ? resolved : null;
            }
        }

        return null;
    }

    /// <summary>
    /// Whether new options are a copy of the ones the constructor was given, as in <c>new FooOptions(options)</c>. They
    /// carry every setting, so the constructor keeps its place, and with it the arguments only it takes.
    /// </summary>
    private static bool CopiesOptionsParameter(IMethodSymbol constructor, BaseObjectCreationExpressionSyntax created)
    {
        if (created.ArgumentList is not { } list) return false;
        foreach (var argument in list.Arguments)
        {
            var value = argument.Expression;
            if (value is BinaryExpressionSyntax coalesce && coalesce.IsKind(SyntaxKind.CoalesceExpression)) value = coalesce.Left;
            if (value is PostfixUnaryExpressionSyntax suppressed) value = suppressed.Operand;
            if (value is not IdentifierNameSyntax name) continue;
            var parameter = constructor.Parameters.FirstOrDefault(candidate => candidate.Name == name.Identifier.ValueText);
            for (var current = parameter?.Type as INamedTypeSymbol; current is not null; current = current.BaseType)
            {
                if (current.Name == "ModelOptions") return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Whether a constructor forwards to another one with options it creates itself, as in
    /// <c>: this(new FooOptions { Width = width })</c>, or to one that does.
    /// </summary>
    private static bool ForwardsNewOptions(INamedTypeSymbol type, IMethodSymbol constructor, int depth = 0)
    {
        // Constructors that call each other in a circle do not compile, but the generator sees them while someone types.
        if (depth > type.InstanceConstructors.Length) return false;
        foreach (var syntaxReference in constructor.DeclaringSyntaxReferences)
        {
            if (syntaxReference.GetSyntax() is not ConstructorDeclarationSyntax declaration
                || declaration.Initializer is not ConstructorInitializerSyntax initializer
                || !initializer.ThisOrBaseKeyword.IsKind(SyntaxKind.ThisKeyword))
                continue;

            var arguments = initializer.ArgumentList.Arguments;
            var target = FindDelegationTarget(type, constructor, arguments);
            if (target is null) continue;

            for (int i = 0; i < arguments.Count; i++)
            {
                if (arguments[i].Expression is not BaseObjectCreationExpressionSyntax created
                    || CopiesOptionsParameter(constructor, created)) continue;

                var targetParameter = arguments[i].NameColon is NameColonSyntax nameColon
                    ? target.Parameters.FirstOrDefault(candidate => string.Equals(
                        candidate.Name, nameColon.Name.Identifier.ValueText, System.StringComparison.Ordinal))
                    : i < target.Parameters.Length ? target.Parameters[i] : null;
                for (var current = targetParameter?.Type as INamedTypeSymbol; current is not null; current = current.BaseType)
                {
                    if (current.Name == "ModelOptions") return true;
                }
            }

            if (ForwardsNewOptions(type, target, depth + 1)) return true;
        }

        return false;
    }

    /// <summary>Whether an expression carries the named parameter's effective value.</summary>
    /// <remarks>
    /// Three shapes all mean "this is where the argument went". A bare identifier is the plain case.
    /// <c>x ?? new Default()</c> and <c>x ?? throw ...</c> carry x, with the right-hand side being
    /// the substitute applied when x is null -- which the member then holds, so replaying it
    /// reproduces both cases. A COPY, <c>new TOptions(x)</c>, is the third: a model that defends
    /// itself against later mutation of the caller's options stores its own copy, and that copy is
    /// the authoritative configuration afterwards. Matching it is safe because the caller still
    /// checks that the MEMBER's type is carried as the parameter's type, so a constructor call that
    /// merely consumes the parameter -- a layer built from a width -- cannot match.
    /// </remarks>
    private static bool CarriesParameter(ExpressionSyntax expression, string parameterName)
    {
        ExpressionSyntax carried = expression;
        for (int unwrapped = 0; unwrapped < 4; unwrapped++)
        {
            switch (carried)
            {
                case BinaryExpressionSyntax coalesce when coalesce.IsKind(SyntaxKind.CoalesceExpression):
                    carried = coalesce.Left;
                    continue;
                case ObjectCreationExpressionSyntax
                {
                    ArgumentList: { Arguments.Count: 1 } copyArguments
                }:
                    carried = copyArguments.Arguments[0].Expression;
                    continue;
                case ParenthesizedExpressionSyntax parenthesized:
                    carried = parenthesized.Expression;
                    continue;
                // A null-preserving copy, `p is null ? null : new List<X>(p)`: the member holds the argument (or
                // its copy) exactly, null included. Without this the parameter fell through to a same-named
                // member that holds something else -- UNetNoisePredictor's built _encoderBlocks instead of the
                // caller's _suppliedEncoderBlocks -- and every clone replayed the wrong value.
                case ConditionalExpressionSyntax conditional
                    when conditional.WhenTrue.IsKind(SyntaxKind.NullLiteralExpression):
                    carried = conditional.WhenFalse;
                    continue;
                case ConditionalExpressionSyntax conditional
                    when conditional.WhenFalse.IsKind(SyntaxKind.NullLiteralExpression):
                    carried = conditional.WhenTrue;
                    continue;
            }

            break;
        }

        return carried is IdentifierNameSyntax identifier
            && string.Equals(identifier.Identifier.ValueText, parameterName, System.StringComparison.Ordinal);
    }

    /// <summary>
    /// The one constructor a <c>: this(...)</c> call can bind to, or null when more than one could.
    /// </summary>
    /// <remarks>
    /// Arity alone is not enough: MGIE forwards eight arguments and has two eight-parameter
    /// constructors. Each argument that passes a parameter straight through carries that
    /// parameter's type, which rules out the overload whose slot cannot hold it. Anything less
    /// certain than a single surviving candidate is left to the existing heuristics rather than
    /// guessed at -- overload resolution is the compiler's job, not this generator's.
    /// </remarks>
    private static IMethodSymbol? FindDelegationTarget(
        INamedTypeSymbol type,
        IMethodSymbol constructor,
        SeparatedSyntaxList<ArgumentSyntax> arguments)
    {
        IMethodSymbol? target = null;
        foreach (var candidate in type.InstanceConstructors)
        {
            if (SymbolEqualityComparer.Default.Equals(candidate, constructor)
                || candidate.Parameters.Length < arguments.Count
                || candidate.Parameters.Count(p => !p.IsOptional) > arguments.Count)
                continue;

            bool compatible = true;
            for (int i = 0; compatible && i < arguments.Count; i++)
            {
                if (arguments[i].NameColon is not null) continue;
                var source = constructor.Parameters.FirstOrDefault(
                    p => CarriesParameter(arguments[i].Expression, p.Name));
                if (source is null || i >= candidate.Parameters.Length) continue;
                compatible = IsCarriedAs(source.Type, candidate.Parameters[i].Type)
                    || IsCarriedAs(candidate.Parameters[i].Type, source.Type);
            }

            if (!compatible) continue;
            if (target is not null) return null;
            target = candidate;
        }

        return target;
    }

    /// <summary>
    /// Finds a constructor value held one ownership boundary below the model.
    /// </summary>
    /// <remarks>
    /// Composite models commonly accept values such as <c>generatorArchitecture</c> and
    /// <c>criticArchitecture</c>, then retain them on <c>Generator.Architecture</c> and
    /// <c>Critic.Architecture</c>. A direct member search sees only the parent's general
    /// <c>Architecture</c> property and maps both parameters to it. The resulting clone is
    /// constructible but structurally wrong. A one-level path whose concatenated member names
    /// exactly equal the parameter name is stronger evidence than that direct suffix match.
    /// </remarks>
    private static IReadOnlyList<ISymbol>? FindNestedSource(INamedTypeSymbol type, IParameterSymbol parameter)
    {
        string parameterName = parameter.Name.Replace("_", string.Empty);
        IReadOnlyList<ISymbol>? found = null;

        for (var current = type; current is not null; current = current.BaseType)
        {
            foreach (var owner in current.GetMembers())
            {
                string ownerName = owner.Name.TrimStart('_');
                if (ownerName.Length == 0
                    || parameterName.Length <= ownerName.Length
                    || !parameterName.StartsWith(ownerName, System.StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string nestedName = parameterName.Substring(ownerName.Length);
                ITypeSymbol? ownerType = owner switch
                {
                    IPropertySymbol { IsStatic: false, IsIndexer: false } property
                        when property.GetMethod is not null && IsCloneConstructionSource(property)
                        => property.Type,
                    IFieldSymbol { IsStatic: false, IsConst: false } field
                        when IsCloneConstructionSource(field) => field.Type,
                    _ => null,
                };
                if (ownerType is not INamedTypeSymbol namedOwner) continue;

                foreach (var nested in namedOwner.GetMembers())
                {
                    if (!string.Equals(nested.Name.TrimStart('_'), nestedName,
                            System.StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    ITypeSymbol? nestedType = nested switch
                    {
                        IPropertySymbol { IsStatic: false, IsIndexer: false } property
                            when property.GetMethod is not null => property.Type,
                        IFieldSymbol { IsStatic: false, IsConst: false } field => field.Type,
                        _ => null,
                    };
                    if (nestedType is null || !IsCarriedAs(nestedType, parameter.Type)) continue;

                    if (found is not null
                        && (!SymbolEqualityComparer.Default.Equals(found[0], owner)
                            || !SymbolEqualityComparer.Default.Equals(found[1], nested)))
                        return null;
                    found = new[] { owner, nested };
                }
            }

            if (found is not null) return found;
        }

        return null;
    }

    /// <summary>
    /// Finds the member that holds what was passed for a constructor parameter.
    /// </summary>
    /// <param name="type">The type being planned.</param>
    /// <param name="parameter">The constructor parameter to source.</param>
    /// <returns>The member's name, or <see langword="null"/> when nothing holds the value.</returns>
    /// <remarks>
    /// <para>
    /// Fields are searched, not only properties, because that is where a model keeps what it was
    /// built from. <c>DDPMModel</c> takes a scheduler and a U-Net and stores them in <c>_unet</c>
    /// and a base-class property; a property-only scan finds one of the two and gives up, which is
    /// why models had no plan at all before this.
    /// </para>
    /// <para>
    /// The naming rule is the one <c>LayerStateGenerator</c> already proved on the layers: the
    /// parameter name itself, an underscore prefix, or the PascalCase form. It is deliberately not a
    /// search for "a field of the right type" -- two constructor parameters of the same type would
    /// then bind in whichever order the members happened to be declared, and the clone would silently
    /// swap them.
    /// </para>
    /// <para>
    /// The type must match, which is what makes a name coincidence harmless: a field that happens to
    /// share a parameter's name but not its type is rejected and the constructor goes unrecorded.
    /// </para>
    /// </remarks>
    internal static string? FindSource(INamedTypeSymbol type, IParameterSymbol parameter)
        => FindSourceMember(type, parameter)?.Name;

    private static ISymbol? FindSourceMember(INamedTypeSymbol type, IParameterSymbol parameter)
    {
        var candidates = new[]
        {
            parameter.Name,
            "_" + parameter.Name,
            char.ToUpperInvariant(parameter.Name[0]) + parameter.Name.Substring(1),
        };

        for (var current = type; current is not null; current = current.BaseType)
        {
            foreach (var candidate in candidates)
            {
                foreach (var member in current.GetMembers(candidate))
                {
                    switch (member)
                    {
                        case IPropertySymbol { IsStatic: false, IsIndexer: false } property
                            when property.GetMethod is not null
                                 && IsCloneConstructionSource(property)
                                 && IsCarriedAs(property.Type, parameter.Type):
                            return property;

                        case IFieldSymbol { IsStatic: false, IsConst: false } field
                            when IsCloneConstructionSource(field)
                                 && IsCarriedAs(field.Type, parameter.Type):
                            return field;
                    }
                }
            }
        }

        // The type fallback is NOT tried here. It runs in a second pass over the whole constructor,
        // once every name match is known, so it can ignore members another parameter already claimed.
        return FindByNameSuffix(type, parameter);
    }

    /// <summary>
    /// Finds the member whose name ends with the parameter's, when the exact name did not match.
    /// </summary>
    /// <param name="type">The type being planned.</param>
    /// <param name="parameter">The constructor parameter to source.</param>
    /// <returns>That member's name, or <see langword="null"/> when there is not exactly one.</returns>
    /// <remarks>
    /// <para>
    /// A qualifying prefix is the common way this library disambiguates a stored argument:
    /// <c>AttentiveNAS</c> keeps its <c>searchSpace</c> in <c>_nasSearchSpace</c>, and
    /// <c>BayTransProtoAlgorithm</c> keeps its <c>options</c> in <c>_algoOptions</c>. Both hold
    /// exactly what the constructor was given; only the name is decorated.
    /// </para>
    /// <para>
    /// Tried BEFORE the type search and preferred over it, because a name that ends with the
    /// parameter's is evidence about THIS parameter, where a unique type is only evidence that
    /// nothing else could be meant. Where two members qualify, neither is chosen.
    /// </para>
    /// </remarks>
    private static ISymbol? FindByNameSuffix(INamedTypeSymbol type, IParameterSymbol parameter)
    {
        var suffix = char.ToUpperInvariant(parameter.Name[0]) + parameter.Name.Substring(1);
        ISymbol? found = null;

        for (var current = type; current is not null; current = current.BaseType)
        {
            var fields = new List<ISymbol>();
            var properties = new List<ISymbol>();

            foreach (var member in current.GetMembers())
            {
                var name = member switch
                {
                    IPropertySymbol { IsStatic: false, IsIndexer: false } p
                        when p.GetMethod is not null && IsCloneConstructionSource(p)
                             && IsCarriedAs(p.Type, parameter.Type) => p.Name,
                    IFieldSymbol { IsStatic: false, IsConst: false } f
                        when IsCloneConstructionSource(f)
                             && IsCarriedAs(f.Type, parameter.Type) => f.Name,
                    _ => null,
                };

                if (name is null) continue;

                // A STORED ARGUMENT IS DECORATED AT EITHER END. A qualifying prefix is the common
                // case (_nasSearchSpace, _bayesOptions); a qualifying suffix is the other one --
                // StackingClassifier takes a `Func<IClassifier<T>> finalEstimator` and keeps it in
                // _finalEstimatorFactory, which holds exactly what the constructor was given.
                //
                // The type check above is what makes this safe rather than loose: the same class
                // also declares _finalEstimator, and that one is refused on TYPE (a classifier, not
                // the factory) before its name is ever considered.
                var bare = name.TrimStart('_');
                var decorated = name.EndsWith(suffix, System.StringComparison.Ordinal)
                    || (bare.Length > parameter.Name.Length
                        && bare.StartsWith(parameter.Name, System.StringComparison.OrdinalIgnoreCase));
                if (!decorated) continue;

                if (member is IFieldSymbol) fields.Add(member); else properties.Add(member);
            }

            // A PROPERTY AND ITS OWN BACKING FIELD ARE ONE VALUE, NOT TWO CANDIDATES. Counting them
            // separately is what made the pair ambiguous, and the ambiguity rule then refused BOTH.
            // Every NAS model is shaped this way -- AttentiveNAS declares `_nasSearchSpace` and
            // exposes `NasSearchSpace => _nasSearchSpace` beside it -- so all eight were reported
            // unrebuildable over a parameter they do store, by the very lookup written to find it.
            // The field is preferred because it is the slot the constructor assigned.
            properties.RemoveAll(p => fields.Any(
                f => string.Equals(f.Name.TrimStart('_'), p.Name, System.StringComparison.OrdinalIgnoreCase)));

            // Anything still standing alongside another is genuinely ambiguous, and neither is chosen.
            var matches = fields.Count + properties.Count;
            if (matches > 1) return null;
            if (matches == 1) found = fields.Count == 1 ? fields[0] : properties[0];

            // Most-derived wins. AttentiveNAS keeps its searchSpace in _nasSearchSpace while a base
            // also exposes SearchSpace; both hold it, and the one the constructor assigned is the one
            // declared alongside that constructor. Refusing the pair left the model unrebuildable
            // over a naming decision that changes nothing about its state.
            if (found is not null) return found;
        }

        return null;
    }

    /// <summary>
    /// Finds the single member of a parameter's exact type, when the name did not match.
    /// </summary>
    /// <param name="type">The type being planned.</param>
    /// <param name="parameter">The constructor parameter to source.</param>
    /// <returns>That member's name, or <see langword="null"/> when there is not exactly one.</returns>
    /// <remarks>
    /// <para>
    /// The name rule alone missed 132 models, all the same way: the constructor takes
    /// <c>options</c> and the field is <c>_algoOptions</c>. The value IS stored -- just not under a
    /// name the rule guesses -- so refusing produced a model that needed a hand-written clone for a
    /// naming choice rather than for anything about its state.
    /// </para>
    /// <para>
    /// EXACTLY ONE, and by exact type. Two members of the same type would bind in whichever order
    /// they happen to be declared, so a clone could silently swap a generator for a discriminator.
    /// Uniqueness is what makes this unambiguous, and it is checked across the whole inheritance
    /// chain rather than one level, because the member usually lives on a base.
    /// </para>
    /// <para>
    /// Base types are excluded from the exact-type search only for very common primitives, where a
    /// unique match is a coincidence rather than a correspondence.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Name-then-type sourcing for a parameter considered on its own, with nothing claimed.
    /// </summary>
    /// <remarks>
    /// For the analyzer, which reports which parameters block a model and must answer that per
    /// parameter. The plan itself resolves a constructor as a whole, so it uses the two passes.
    /// </remarks>
    internal static string? FindAnySource(INamedTypeSymbol type, IParameterSymbol parameter)
        => FindSource(type, parameter) ?? FindUniqueByType(type, parameter, NothingClaimed)?.Name;

    private static readonly HashSet<string> NothingClaimed = new(System.StringComparer.Ordinal);

    private static ISymbol? FindUniqueByType(
        INamedTypeSymbol type,
        IParameterSymbol parameter,
        HashSet<string> claimed)
    {
        // A lone int or string field matching a lone int or string parameter says nothing: those
        // types recur, and the match would be luck. Richer types are genuinely identifying.
        if (parameter.Type.SpecialType is not SpecialType.None) return null;
        if (parameter.Type.TypeKind == TypeKind.Enum) return null;

        var fields = new List<ISymbol>();
        var properties = new List<ISymbol>();

        for (var current = type; current is not null; current = current.BaseType)
        {
            foreach (var member in current.GetMembers())
            {
                string? name = member switch
                {
                    IPropertySymbol { IsStatic: false, IsIndexer: false } p
                        when p.GetMethod is not null && IsCloneConstructionSource(p)
                             && IsSameType(p.Type, parameter.Type) => p.Name,
                    IFieldSymbol { IsStatic: false, IsConst: false } f
                        when IsCloneConstructionSource(f)
                             && IsSameType(f.Type, parameter.Type) => f.Name,
                    _ => null,
                };

                if (name is null) continue;

                // Spoken for by a parameter that matched it by name, so it is not evidence about
                // this one -- that is what lets the last unclaimed member of a repeated type resolve.
                if (claimed.Contains(name)) continue;

                if (member is IFieldSymbol) fields.Add(member); else properties.Add(member);
            }
        }

        // A property and its own backing field are one value here too, for the same reason they are
        // in FindByNameSuffix: counting them separately made a type that occurs exactly once look
        // like it occurred twice, and "not unique" then refused it. The projector a self-supervised
        // method is built with is stored as _projector and read back through Projector, so the pair
        // alone was enough to lose it.
        properties.RemoveAll(p => fields.Any(
            f => string.Equals(f.Name.TrimStart('_'), p.Name, System.StringComparison.OrdinalIgnoreCase)));

        if (fields.Count + properties.Count != 1) return null;

        return fields.Count == 1 ? fields[0] : properties[0];
    }

    /// <summary>Scratch storage is derived runtime state, never constructor configuration.</summary>
    private static bool IsCloneConstructionSource(ISymbol member)
        => ParameterMemberSemanticModel.Classify(member).Kind
            != ParameterMemberSemanticModel.Kind.Scratch;

    /// <summary>
    /// Compares two types ignoring nullable annotation.
    /// </summary>
    /// <param name="a">The first type.</param>
    /// <param name="b">The second type.</param>
    /// <returns><see langword="true"/> when they are the same type.</returns>
    private static bool IsSameType(ITypeSymbol a, ITypeSymbol b)
        => SymbolEqualityComparer.Default.Equals(
            a.WithNullableAnnotation(NullableAnnotation.None),
            b.WithNullableAnnotation(NullableAnnotation.None));

    /// <summary>
    /// Determines whether a member's value can be passed for a parameter without a conversion.
    /// </summary>
    /// <param name="property">The member's type.</param>
    /// <param name="parameter">The parameter type.</param>
    /// <returns><see langword="true"/> when the value is passable as-is.</returns>
    /// <remarks>
    /// Reference conversions only -- a base class or an implemented interface. Numeric and
    /// user-defined conversions are deliberately refused: the value is passed through
    /// <c>ConstructorInfo.Invoke</c>, which performs no user-defined conversion, so accepting one
    /// here would produce a plan that compiles and then throws at the point of cloning.
    /// </remarks>
    private static bool IsCarriedAs(ITypeSymbol property, ITypeSymbol parameter)
    {
        var from = property.WithNullableAnnotation(NullableAnnotation.None);
        var to = parameter.WithNullableAnnotation(NullableAnnotation.None);

        if (SymbolEqualityComparer.Default.Equals(from, to)) return true;

        // A resolved optional value is commonly stored in a non-nullable field: constructors spell
        // `int? outputChannels = null` and then persist `_outputChannels = outputChannels ?? input`.
        // Passing that stored int back to ConstructorInfo for Nullable<int> is the exact CLR boxing
        // representation of a nullable with HasValue=true. Refusing it pinned outputChannels (and
        // similar shape-bearing options) to null, rebuilding custom predictors with default widths.
        if (to is INamedTypeSymbol
            {
                OriginalDefinition.SpecialType: SpecialType.System_Nullable_T,
                TypeArguments.Length: 1
            } nullable
            && SymbolEqualityComparer.Default.Equals(
                from, nullable.TypeArguments[0].WithNullableAnnotation(NullableAnnotation.None)))
        {
            return true;
        }

        for (var b = (from as INamedTypeSymbol)?.BaseType; b is not null; b = b.BaseType)
        {
            if (SymbolEqualityComparer.Default.Equals(b.WithNullableAnnotation(NullableAnnotation.None), to))
            {
                return true;
            }
        }

        if (from.AllInterfaces.Any(i =>
            SymbolEqualityComparer.Default.Equals(i.WithNullableAnnotation(NullableAnnotation.None), to)))
        {
            return true;
        }

        // THE MEMBER MAY HOLD THE ARGUMENT MORE GENERALLY THAN THE CONSTRUCTOR TAKES IT. A time
        // series model passes its ARModelOptions to the base and reads it back off the base's
        // Options property, whose type is the general options base -- the model's own clone did
        // `new ARModel<T>((ARModelOptions<T>)Options)`, downcasting exactly this way. Refusing the
        // pair left three models unrebuildable over a value they never stopped holding.
        //
        // Safe because it is the RUNTIME value that settles it: CloneEngine now skips a candidate
        // constructor whose argument is not an instance of the parameter type, so a member that
        // happens to hold something else moves on to the next candidate instead of throwing.
        for (var b = (to as INamedTypeSymbol)?.BaseType; b is not null; b = b.BaseType)
        {
            if (SymbolEqualityComparer.Default.Equals(b.WithNullableAnnotation(NullableAnnotation.None), from))
            {
                return true;
            }
        }

        return to.AllInterfaces.Any(i =>
            SymbolEqualityComparer.Default.Equals(i.WithNullableAnnotation(NullableAnnotation.None), from));
    }

}
