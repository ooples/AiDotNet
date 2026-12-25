using System.Collections.Immutable;
using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;

namespace AiDotNet.Generators;

/// <summary>
/// Emits <c>ModelTestScale.CreateBoundedOptions</c>, which builds a size-bounded instance of any
/// model options type without a line of hand-written per-model code.
/// </summary>
/// <remarks>
/// <para>
/// WHY THIS EXISTS. Constructing models at their paper-faithful defaults is correct and must stay
/// that way, but a diagnostic sweep that builds every model cannot afford it: an LLM-scale model is
/// tens of gigabytes of weights, and six of them were killing the clone sweep outright. The
/// responses to that had all been hand-written and were multiplying -- four per-family branches in
/// AllModelsCloneTests.CreateBoundedOptions (Nemotron, codec TTS, foundational VLM), and seven
/// ForTesting/CreateForTesting factories across ResNet, EfficientNet and DenseNet plus their
/// configuration classes. Every new large model added another. This replaces all of them.
/// </para>
/// <para>
/// HOW A KNOB IS RECOGNISED. A settable numeric property whose name matches the size vocabulary
/// below, on a type whose name ends in Options or Configuration. Names, not values, because the
/// value IS the paper default and carries no marker distinguishing "hidden width" from "vocabulary
/// id" -- the name is the only signal the source carries. The vocabulary is deliberately narrow and
/// listed in one place so it can be read and argued with.
/// </para>
/// <para>
/// WHY GUESSING WRONG IS CHEAP HERE. This code path is reachable only from test-scale construction.
/// A missed knob leaves that model large, which is the status quo; a wrongly matched property makes
/// one test fixture smaller than intended. Neither can affect a model a user constructs, because
/// nothing in the shipping construction path calls it.
/// </para>
/// <para>
/// CLAMP, NEVER RAISE. A knob already at or below its bound is left alone, so a model whose defaults
/// are already small is untouched rather than being rewritten to a different small value.
/// </para>
/// </remarks>
[Generator]
public class TestScaleOptionsGenerator : IIncrementalGenerator
{
    private const string DimensionDivisibilityAttributeName =
        "AiDotNet.Attributes.DimensionDivisibilityAttribute";

    private const string TestScaleValueAttributeName =
        "AiDotNet.Attributes.TestScaleValueAttribute";

    /// <summary>Names that must KEEP their value even though they are ints above the cap.</summary>
    /// <remarks>
    /// An allow-list of size words cannot work here and the attempt is instructive: bounding CSM by
    /// name matched its dims but missed NumCodebooks, CodecFrameRate and MaxCodecFrames, leaving
    /// small widths driving a huge frame count. That is WORSE than leaving it alone -- the model
    /// stopped OOMing and started stalling past the drain budget instead. Every new family would
    /// add more words to chase.
    ///
    /// So the rule is inverted: an int knob above the cap is shrunk unless it is semantically fixed.
    /// A missed knob is then the safe direction (a value stays large), and the deny-list holds only
    /// things whose MEANING is the number -- a sample rate is 16000 Hz because audio is 16 kHz, not
    /// because someone chose a big model.
    /// </remarks>
    private static readonly string[] SemanticallyFixed =
    {
        // INVERSE KNOBS: shrinking these INCREASES work, so they must never be capped. A smaller
        // hop or patch produces MORE frames or patches from the same input, and a smaller stride
        // downsamples less. Capping HopSize to 16 is what made CSM stall even though every other
        // number was smaller than the hand-written config -- the model was doing far more work at
        // "reduced" scale. This is the one direction where a wrong guess is expensive, which is why
        // they live in the leave-alone list rather than getting a cap of their own.
        "HopSize",
        "FftSize",      // a SMALLER analysis window yields more frames, exactly like HopSize
        "NFft",
        "WinLength",
        "Stride",
        "PatchSize",
        "Downsample",
        "PoolSize",
        "WindowSize",
        "SampleRate",
        "Seed",
        "RandomState",
        "Version",
        "Rank",         // LoRA rank is already small and load-bearing
        "Axis",
        "Precision",
        "DeviceId",
        "Port",
        "Timeout",
        "Year",
    };




    /// <summary>Factor applied to any declared integer above <see cref="SmallEnough"/>.</summary>
    /// <remarks>
    /// 32 turns paper-scale widths into test-scale ones (1536 -> 48, 768 -> 24, 4096 -> 128) while
    /// leaving the structure recognisable. It is a ratio rather than a target, so nothing has to
    /// know what the number MEANS.
    /// </remarks>
    private const int ScaleDivisor = 32;

    /// <summary>Floor for a scaled integer, and the value at or below which nothing changes.</summary>
    /// <remarks>
    /// A pure ratio is not enough on its own. A classifier backbone downsamples by 32x, so scaling
    /// a 224-wide input to 7 collapses the spatial extent before the classifier and 35 vision tests
    /// fail -- the same collapse an earlier absolute "spatial" tier existed to prevent. A floor
    /// achieves it without classifying names: 224 becomes 32, 1536 becomes 48, and anything already
    /// at or below 32 is untouched, so nothing is ever RAISED.
    /// </remarks>
    private const int MinimumScaled = 32;

    /// <summary>Legacy alias retained for the emitted-constant name only.</summary>
    private const int SmallEnough = MinimumScaled;




    /// <inheritdoc/>
    /// <remarks>
    /// Driven from the COMPILATION, not a syntax provider. The syntax-provider form yielded 742
    /// types when the project was built directly and 0 when it was built as a dependency of the test
    /// project -- an empty table that still compiled, so every caller silently got unbounded
    /// options and four rounds of investigation were run against bounds that were never applied.
    /// Walking the compilation's namespaces is deterministic and cannot half-populate.
    /// </remarks>
    public void Initialize(IncrementalGeneratorInitializationContext context)
    {
        context.RegisterSourceOutput(
            context.CompilationProvider,
            static (spc, compilation) =>
            {
                if (ReferencedAssemblyDefinesModelTestScale(compilation)) return;
                Execute(spc, CollectOptionTypes(compilation));
            });
    }

    private const string ModelTestScaleMetadataName = "AiDotNet.Testing.ModelTestScale";

    /// <summary>Whether an assembly this compilation references already carries the table.</summary>
    /// <remarks>
    /// A copy emitted here would shadow that one for every lookup in this compilation. Execute's empty-table guard
    /// assumed the test assembly declares no options types; OptionPerturbationTests.DepthOptions broke that, and the
    /// test assembly's one-knob table answered every generated fixture, so CreateBoundedOptions returned null for
    /// QwenVLOptions and every other type in AiDotNet's table. Deferring to the referenced table holds whatever
    /// options types a referencing assembly declares.
    /// </remarks>
    private static bool ReferencedAssemblyDefinesModelTestScale(Compilation compilation)
    {
        foreach (var reference in compilation.References)
        {
            if (compilation.GetAssemblyOrModuleSymbol(reference) is IAssemblySymbol assembly
                && !SymbolEqualityComparer.Default.Equals(assembly, compilation.Assembly)
                && assembly.GetTypeByMetadataName(ModelTestScaleMetadataName) is not null)
            {
                return true;
            }
        }

        return false;
    }

    private static ImmutableArray<INamedTypeSymbol?> CollectOptionTypes(Compilation compilation)
    {
        var found = ImmutableArray.CreateBuilder<INamedTypeSymbol?>();
        var queue = new System.Collections.Generic.Queue<INamespaceOrTypeSymbol>();
        queue.Enqueue(compilation.Assembly.GlobalNamespace);

        while (queue.Count > 0)
        {
            var current = queue.Dequeue();
            foreach (var member in current.GetMembers())
            {
                if (member is INamespaceSymbol childNamespace)
                {
                    queue.Enqueue(childNamespace);
                    continue;
                }

                if (member is not INamedTypeSymbol type) continue;

                // Nested types can carry options too; keep walking.
                queue.Enqueue(type);

                if (type.TypeKind != TypeKind.Class) continue;
                if (!type.Name.EndsWith("Options") && !type.Name.EndsWith("Configuration")) continue;
                if (!HasParameterlessConstructor(type) && !HasSynthesizableConstructor(type)) continue;

                found.Add(type);
            }
        }

        return found.ToImmutable();
    }

    private static bool HasParameterlessConstructor(INamedTypeSymbol? symbol)
    {
        if (symbol is null || symbol.IsAbstract || symbol.IsStatic) return false;
        if (symbol.DeclaredAccessibility != Accessibility.Public) return false;

        // Only a type the harness can actually new up is worth an entry.
        return symbol.InstanceConstructors.Any(c =>
            c.Parameters.Length == 0 && c.DeclaredAccessibility == Accessibility.Public);
    }

    /// <summary>Whether a constructor-only type can be built from synthesized arguments.</summary>
    /// <remarks>
    /// The three vision configurations (ResNet, EfficientNet, DenseNet) are IMMUTABLE: constructor
    /// only, zero settable properties, so the clamp-a-property mechanism cannot touch them. They are
    /// the last hand-written test-scale logic in the library, and they all share one shape --
    /// (SomeVariant variant, int numClasses, ...optionals). Named arguments let the generator supply
    /// only the parameters worth bounding and leave every default alone.
    ///
    /// Deliberately narrow: every REQUIRED parameter must be an int or an enum. Anything else (a
    /// path, a delegate, another options object) means the generator cannot honestly invent a value,
    /// and the type is skipped rather than guessed at.
    /// </remarks>
    private static bool HasSynthesizableConstructor(INamedTypeSymbol type)
        => PickSynthesizableConstructor(type) is not null;

    /// <summary>Gets inherited, declarative integer divisibility relationships for an options type.</summary>
    private static System.Collections.Generic.List<(string Dimension, string Divisor)>
        GetDivisibilityConstraints(INamedTypeSymbol type)
    {
        var constraints = new System.Collections.Generic.List<(string Dimension, string Divisor)>();
        var seen = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);

        for (var walk = type; walk is not null && walk.SpecialType != SpecialType.System_Object; walk = walk.BaseType)
        {
            foreach (var attribute in walk.GetAttributes())
            {
                if (attribute.AttributeClass?.ToDisplayString() != DimensionDivisibilityAttributeName)
                    continue;
                if (attribute.ConstructorArguments.Length != 2)
                    continue;
                if (attribute.ConstructorArguments[0].Value is not string dimension
                    || attribute.ConstructorArguments[1].Value is not string divisor)
                    continue;
                if (!seen.Add(dimension + "\0" + divisor))
                    continue;

                constraints.Add((dimension, divisor));
            }
        }

        return constraints;
    }

    private static IMethodSymbol? PickSynthesizableConstructor(INamedTypeSymbol type)
    {
        if (type.IsAbstract || type.IsStatic || type.IsGenericType) return null;
        if (type.DeclaredAccessibility != Accessibility.Public) return null;

        IMethodSymbol? best = null;
        foreach (var ctor in type.InstanceConstructors)
        {
            if (ctor.DeclaredAccessibility != Accessibility.Public) continue;
            if (ctor.Parameters.Length == 0) continue;

            bool usable = true;
            foreach (var parameter in ctor.Parameters)
            {
                if (parameter.HasExplicitDefaultValue) continue;
                if (parameter.Type.TypeKind == TypeKind.Enum) continue;
                if (parameter.Type.SpecialType == SpecialType.System_Int32) continue;
                usable = false;
                break;
            }

            if (!usable) continue;

            // Fewest required parameters wins: the least invented state.
            int required = ctor.Parameters.Count(x => !x.HasExplicitDefaultValue);
            int bestRequired = best is null
                ? int.MaxValue
                : best.Parameters.Count(x => !x.HasExplicitDefaultValue);
            if (required < bestRequired) best = ctor;
        }

        return best;
    }

    /// <summary>Renders the named arguments for a synthesized constructor call.</summary>
    private static string? RenderSynthesizedArguments(IMethodSymbol constructor)
    {
        var parts = new System.Collections.Generic.List<string>();

        foreach (var parameter in constructor.Parameters)
        {
            if (parameter.Type.TypeKind == TypeKind.Enum)
            {
                // FIRST declared member. Variant enums are conventionally ordered smallest-first
                // (ResNet18, EfficientNetB0, DenseNet121), which is exactly the test-scale choice
                // the hand-written CreateForTesting made by hand.
                // PREFER A "Custom" MEMBER. A variant enum that offers Custom means "use the
                // dimensions I pass rather than the paper preset", which is exactly what test-scale
                // construction wants -- EfficientNet's hand-written factory chose Custom with a
                // 32x32 input, and taking B0 instead both changed the reported variant and left the
                // model too large for the mini-network size gate. Falling back to the first member
                // keeps ResNet18 and DenseNet121, where first IS smallest.
                var members = parameter.Type.GetMembers()
                    .OfType<IFieldSymbol>()
                    .Where(f => f.HasConstantValue)
                    .ToArray();
                // A "Custom" member is TEMPTING and wrong on its own: it means "use the multipliers
                // I pass", and supplying the variant without its companion custom* parameters
                // produced a degenerate EfficientNet -- 35 failures against 2. Until the generator
                // can supply the companions too, take the first member, which is smallest for the
                // variant enums that exist (ResNet18, EfficientNetB0, DenseNet121).
                // A "Custom" member means "use the values I pass" -- exactly test-scale intent --
                // but ONLY if the companion custom* parameters are supplied with it. Choosing it
                // bare produced a degenerate EfficientNet (35 failures against 2), so it is taken
                // only when this constructor actually offers those companions.
                // EVERY companion must be supplyable, not merely present. EfficientNet offers
                // customInputHeight and two multipliers, all int?/double? the generator can fill.
                // DenseNet offers customBlockLayers, an array it cannot invent -- taking Custom
                // there produced a model that missed its size thresholds. Partial custom state is
                // worse than the preset.
                var companions = constructor.Parameters
                    .Where(x => x.Name.StartsWith("custom", System.StringComparison.OrdinalIgnoreCase))
                    .ToArray();
                var hasCompanions = companions.Length > 0 && companions.All(IsSupplyableCompanion);
                var firstMember = (hasCompanions
                        ? members.FirstOrDefault(f =>
                            string.Equals(f.Name, "Custom", System.StringComparison.Ordinal))
                        : null)
                    ?? members.FirstOrDefault();
                if (firstMember is null)
                {
                    if (parameter.HasExplicitDefaultValue) continue;
                    return null;
                }

                var enumName = parameter.Type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
                parts.Add($"{parameter.Name}: {enumName}.{firstMember.Name}");
                continue;
            }

            // Nullable companions to a Custom variant. Without these the variant has nothing to
            // work from; with them it is the smallest honest configuration the type can express.
            if (parameter.Type is INamedTypeSymbol nullable
                && nullable.OriginalDefinition.SpecialType == SpecialType.System_Nullable_T
                && parameter.Name.StartsWith("custom", System.StringComparison.OrdinalIgnoreCase))
            {
                var inner = nullable.TypeArguments[0];
                if (inner.SpecialType == SpecialType.System_Int32)
                {
                    // Scaled from the declared default, or a small concrete value when there is
                    // none to scale. No cap tier, so no name has to be classified.
                    var companionDefault = parameter.HasExplicitDefaultValue
                        && parameter.ExplicitDefaultValue is int companionDeclared
                            ? companionDeclared
                            : 32;
                    parts.Add($"{parameter.Name}: ScaleDeclaredInteger({companionDefault})");
                    continue;
                }

                if (inner.SpecialType == SpecialType.System_Double)
                {
                    // A multiplier of one keeps the variant's own proportions.
                    parts.Add($"{parameter.Name}: 1.0");
                    continue;
                }
            }

            // An int[] companion describes a per-STAGE structure -- DenseNet's customBlockLayers
            // is layers-per-dense-block. Four stages is the near-universal backbone convention
            // (ResNet, DenseNet and EfficientNet all use four), and each stage takes the count cap,
            // which reproduces the hand-written [2, 2, 2, 2] exactly.
            if (parameter.Type is IArrayTypeSymbol array
                && array.ElementType.SpecialType == SpecialType.System_Int32
                && parameter.Name.StartsWith("custom", System.StringComparison.OrdinalIgnoreCase))
            {
                var stages = string.Join(", ", Enumerable.Repeat("2", BackboneStages));
                parts.Add($"{parameter.Name}: new int[] {{ {stages} }}");
                continue;
            }

            if (parameter.Type.SpecialType != SpecialType.System_Int32) continue;

            bool scalable = IsScalable(parameter.Name);

            // CLAMP, NEVER RAISE -- for constructor arguments too. A property is compared against
            // its live value; a constructor parameter has only its DECLARED DEFAULT, and skipping
            // that comparison is what made this raise values instead of lowering them. inputChannels
            // defaults to 3 for RGB, and passing the cap of 16 built a stem expecting 16-channel
            // input that every 3-channel image then failed against: "Expected input depth 16, but
            // got 3", 41 tests. When the default is already at or below the bound, say nothing and
            // let the default stand.
            // A declared default is scaled in place; anything not scalable keeps its own value,
            // which for an optional parameter means saying nothing at all.
            if (parameter.HasExplicitDefaultValue
                && parameter.ExplicitDefaultValue is int declaredDefault)
            {
                if (!scalable) continue;
                parts.Add($"{parameter.Name}: ScaleDeclaredInteger({declaredDefault})");
                continue;
            }

            if (!scalable)
            {
                // Semantically fixed: only supply it when it is required, and then with its own
                // declared default if it has one.
                if (parameter.HasExplicitDefaultValue) continue;
                parts.Add(
                    $"{parameter.Name}: Override(overrides, \"{parameter.Name}\", "
                        + $"{DefaultRequiredInt(parameter.Name)})");
                continue;
            }

            parts.Add(
                $"{parameter.Name}: Override(overrides, \"{parameter.Name}\", "
                    + $"{DefaultRequiredInt(parameter.Name)})");
        }

        return parts.Count == 0 ? null : string.Join(", ", parts);
    }

    /// <summary>Value for a required int the bounds vocabulary has nothing to say about.</summary>
    /// <remarks>Ten, matching the class count the hand-written vision fixtures used.</remarks>
    private static int DefaultRequiredInt(string parameterName) => 10;

    /// <summary>Stages in a conventional convolutional backbone.</summary>
    /// <remarks>Four, as ResNet, DenseNet and EfficientNet all use.</remarks>
    private const int BackboneStages = 4;

    /// <summary>Whether the generator can honestly invent a value for a Custom companion.</summary>
    private static bool IsSupplyableCompanion(IParameterSymbol parameter)
    {
        if (parameter.Type is IArrayTypeSymbol array)
            return array.ElementType.SpecialType == SpecialType.System_Int32;

        if (parameter.Type is not INamedTypeSymbol named) return false;
        if (named.OriginalDefinition.SpecialType != SpecialType.System_Nullable_T) return false;

        var inner = named.TypeArguments[0].SpecialType;
        return inner == SpecialType.System_Int32 || inner == SpecialType.System_Double;
    }

    private static void Execute(SourceProductionContext context, ImmutableArray<INamedTypeSymbol?> types)
    {
        // EMIT NOTHING WHEN THERE IS NOTHING TO BOUND. This generator is attached to more than one
        // compilation, and the test assembly declares no options types, so it produced a SECOND,
        // EMPTY ModelTestScale there. Being in the test assembly itself, that copy won every lookup
        // and CreateBoundedOptions silently returned unbounded options -- while the real table in
        // AiDotNet carried 1193 types. The symptom was invisible: it compiled, returned non-null,
        // and every value came back at its paper default. Four investigations into "which knob is
        // wrong" were run against bounds that were never applied.
        if (types.IsDefaultOrEmpty) return;

        var sb = new StringBuilder();
        sb.AppendLine("// <auto-generated/>");
        sb.AppendLine("#nullable enable");
        sb.AppendLine("namespace AiDotNet.Testing;");
        sb.AppendLine();
        sb.AppendLine("/// <summary>Size-bounded construction of model options, for diagnostic sweeps.</summary>");
        sb.AppendLine("/// <remarks>");
        sb.AppendLine("/// Generated by TestScaleOptionsGenerator. Do not hand-edit, and do not add per-model");
        sb.AppendLine("/// branches anywhere else -- extend the size vocabulary in the generator instead.");
        sb.AppendLine("/// The knobs are a TABLE applied reflectively rather than emitted as typed property");
        sb.AppendLine("/// assignments, because many options types are generic: a typed assignment would need");
        sb.AppendLine("/// typeof(Foo&lt;T&gt;) with no T in scope, while the open definition keys a table fine.");
        sb.AppendLine("/// </remarks>");
        sb.AppendLine("public static class ModelTestScale");
        sb.AppendLine("{");
        // Constructor-only types get a direct, strongly-typed branch: there is no property to clamp,
        // so the bound has to be applied at construction.
        var synthesized = new StringBuilder();
        int synthesizedCount = 0;
        foreach (var type in types)
        {
            if (type is null || HasParameterlessConstructor(type)) continue;

            var ctor = PickSynthesizableConstructor(type);
            if (ctor is null) continue;

            var arguments = RenderSynthesizedArguments(ctor);
            if (arguments is null) continue;

            var typeName = type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
            synthesized.AppendLine($"        if (optionsType == typeof({typeName}))");
            synthesized.AppendLine("        {");
            synthesized.AppendLine("            try");
            synthesized.AppendLine("            {");
            synthesized.AppendLine($"                return new {typeName}({arguments});");
            synthesized.AppendLine("            }");
            synthesized.AppendLine("            catch (global::System.Exception)");
            synthesized.AppendLine("            {");
            synthesized.AppendLine("                // A configuration that validates its arguments may reject a bounded");
            synthesized.AppendLine("                // combination; that is not a failure, the caller falls back.");
            synthesized.AppendLine("                return null;");
            synthesized.AppendLine("            }");
            synthesized.AppendLine("        }");
            synthesized.AppendLine();
            synthesizedCount++;
        }

        // A single initializer with thousands of converted tuples can exhaust Roslyn's nullable walker.
        // Keep its analysis bounded while filling one flat array in the original discovery order.
        const int knobsPerMethod = 256;
        const string knobType = "(global::System.Type Type, string Property)";
        sb.AppendLine($"    private static readonly {knobType}[] Knobs = CreateKnobs();");

        var seen = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);
        int typeCount = 0;
        int knobCount = 0;

        foreach (var type in types)
        {
            if (type is null) continue;

            var fullName = type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
            if (!seen.Add(fullName)) continue;

            // INHERITED KNOBS COUNT. GetMembers() returns only directly declared members, and an
            // options type routinely inherits its dimensions from a family base: CSMOptions declares
            // almost nothing and takes its sizes from CodecTtsOptions. The hand-written branch this
            // replaces used IsAssignableFrom, so it covered the whole family; keying on the exact
            // type without walking the base chain silently bounded nothing for every derived type,
            // and CSM went from passing to stalling past the drain budget.
            var allProperties = new System.Collections.Generic.List<IPropertySymbol>();
            var declaredNames = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);
            for (var walk = type; walk is not null && walk.SpecialType != SpecialType.System_Object; walk = walk.BaseType)
            {
                foreach (var property in walk.GetMembers().OfType<IPropertySymbol>())
                {
                    // A derived override shadows the base declaration; first one wins.
                    if (declaredNames.Add(property.Name)) allProperties.Add(property);
                }
            }

            var knobs = allProperties
                .Where(p => p.DeclaredAccessibility == Accessibility.Public
                    && p.SetMethod is { DeclaredAccessibility: Accessibility.Public }
                    && !p.IsStatic
                    && p.Type.SpecialType == SpecialType.System_Int32
                    && !IsMarkedNotScaled(p)
                    && !ClassExemptsFromScaling(type, p.Name))
                .Select(p => p.Name)
                .Where(IsScalable)
                .ToArray();

            if (knobs.Length == 0) continue;

            // Open generic definition for a generic type; the closed type keys back to it at runtime.
            var typeOfArgument = type.IsGenericType
                ? type.ConstructUnboundGenericType().ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)
                : fullName;

            foreach (var property in knobs)
            {
                if (knobCount % knobsPerMethod == 0)
                {
                    if (knobCount != 0) sb.AppendLine("    }");
                    sb.AppendLine();
                    sb.AppendLine($"    private static void FillKnobs{knobCount / knobsPerMethod}({knobType}[] entries)");
                    sb.AppendLine("    {");
                }

                sb.AppendLine($"        entries[{knobCount}] = (typeof({typeOfArgument}), \"{property}\");");
                knobCount++;
            }

            typeCount++;
        }

        if (knobCount != 0) sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine($"    private static {knobType}[] CreateKnobs()");
        sb.AppendLine("    {");
        sb.AppendLine($"        var entries = new {knobType}[{knobCount}];");
        for (int start = 0; start < knobCount; start += knobsPerMethod)
        {
            sb.AppendLine($"        FillKnobs{start / knobsPerMethod}(entries);");
        }

        sb.AppendLine("        return entries;");
        sb.AppendLine("    }");
        sb.AppendLine();

        // WIDTH ARRAYS. A paper rebuild often states per-stage widths as an int[] (WaveGrad's upsample
        // channels [512, 512, 256, 128, 128]), which the int table cannot see, so the model stayed at paper
        // scale under the sweep. Arrays are matched by an ALLOW-list of width words, unlike scalars: an int[]
        // knob is as often a set of analysis windows, FFT sizes, hops or seasonal periods, where shrinking
        // changes the meaning or the work, so only a name that says "width" is scaled.
        sb.AppendLine("    private static readonly (global::System.Type Type, string Property)[] ArrayKnobs =");
        sb.AppendLine("    {");
        var arraySeen = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);
        int arrayKnobCount = 0;
        foreach (var type in types)
        {
            if (type is null) continue;
            var fullName = type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
            if (!arraySeen.Add(fullName)) continue;
            var declaredNames = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);
            var arrayKnobs = new System.Collections.Generic.List<string>();
            for (var walk = type; walk is not null && walk.SpecialType != SpecialType.System_Object; walk = walk.BaseType)
            {
                foreach (var property in walk.GetMembers().OfType<IPropertySymbol>())
                {
                    if (!declaredNames.Add(property.Name)) continue;
                    if (property.DeclaredAccessibility != Accessibility.Public
                        || property.SetMethod is not { DeclaredAccessibility: Accessibility.Public }
                        || property.IsStatic
                        || property.Type is not IArrayTypeSymbol { Rank: 1 } array
                        || array.ElementType.SpecialType != SpecialType.System_Int32
                        || !IsScalable(property.Name)
                        || !NamesAWidth(property.Name)
                        || IsMarkedNotScaled(property)
                        || ClassExemptsFromScaling(type, property.Name)) continue;
                    arrayKnobs.Add(property.Name);
                }
            }
            var typeOfArgument = type.IsGenericType
                ? type.ConstructUnboundGenericType().ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)
                : fullName;
            foreach (var property in arrayKnobs)
            {
                sb.AppendLine($"        (typeof({typeOfArgument}), \"{property}\"),");
                arrayKnobCount++;
            }
        }
        sb.AppendLine("    };");
        sb.AppendLine();

        // DECLARED TEST-SCALE VALUES. A nullable size whose null means "the model's paper value" has nothing to divide:
        // the paper number lives in each model's constructor because one options type serves many papers
        // (DiffusionModelOptions.NoisePredictor serves every diffusion model). [TestScaleValue(n)] names the value
        // test-scale construction gives it instead; null or anything larger becomes n, and a smaller value is kept.
        sb.AppendLine("    private static readonly (global::System.Type Type, string Property, int Value)[] ValueKnobs =");
        sb.AppendLine("    {");
        var valueSeen = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);
        int valueKnobCount = 0;
        foreach (var type in types)
        {
            if (type is null) continue;
            var fullName = type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
            if (!valueSeen.Add(fullName)) continue;
            var typeOfArgument = type.IsGenericType
                ? type.ConstructUnboundGenericType().ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)
                : fullName;
            var declaredNames = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);
            for (var walk = type; walk is not null && walk.SpecialType != SpecialType.System_Object; walk = walk.BaseType)
            {
                foreach (var property in walk.GetMembers().OfType<IPropertySymbol>())
                {
                    if (!declaredNames.Add(property.Name)) continue;
                    if (property.DeclaredAccessibility != Accessibility.Public
                        || property.SetMethod is not { DeclaredAccessibility: Accessibility.Public }
                        || property.IsStatic
                        || !IsIntOrNullableInt(property.Type)) continue;
                    var value = DeclaredTestScaleValue(property);
                    if (value is null) continue;
                    sb.AppendLine($"        (typeof({typeOfArgument}), \"{property.Name}\", {value.Value}),");
                    valueKnobCount++;
                }
            }
        }
        sb.AppendLine("    };");
        sb.AppendLine();
        sb.AppendLine("    private static readonly (global::System.Type Type, string Dimension, string Divisor)[] DivisibilityConstraints =");
        sb.AppendLine("    {");

        var constraintSeen = new System.Collections.Generic.HashSet<string>(System.StringComparer.Ordinal);
        int constraintCount = 0;
        foreach (var type in types)
        {
            if (type is null) continue;

            var fullName = type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
            if (!constraintSeen.Add(fullName)) continue;

            var typeOfArgument = type.IsGenericType
                ? type.ConstructUnboundGenericType().ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)
                : fullName;
            foreach (var (dimension, divisor) in GetDivisibilityConstraints(type))
            {
                sb.AppendLine($"        (typeof({typeOfArgument}), \"{dimension}\", \"{divisor}\"),");
                constraintCount++;
            }
        }

        // Do not emit a local ModelTestScale that has no way to bound any discovered type. Source
        // generators run in every referencing compilation; an empty generated type in the test
        // assembly shadows the useful implementation from AiDotNet and makes every request fall
        // back to paper-scale defaults. A constraint-only type is useful even when its current
        // values already satisfy the relationship, so constraints count as supported behavior.
        if (knobCount == 0 && arrayKnobCount == 0 && valueKnobCount == 0 && synthesizedCount == 0 && constraintCount == 0) return;

        sb.AppendLine("    };");
        sb.AppendLine();
        sb.AppendLine("    /// <summary>Creates an options instance with its size knobs clamped down.</summary>");
        sb.AppendLine("    /// <param name=\"optionsType\">The options or configuration type to build.</param>");
        sb.AppendLine("    /// <returns>A bounded instance, or null when the type cannot be bounded.</returns>");
        sb.AppendLine("    /// <param name=\"overrides\">");
        sb.AppendLine("    /// Caller-supplied values by parameter or property name, applied INSTEAD of the");
        sb.AppendLine("    /// generated bound. Some values are the caller's intent, not a size the generator");
        sb.AppendLine("    /// can infer -- numClasses is the obvious one: a hand-written test factory took it");
        sb.AppendLine("    /// as an argument, and inventing 16 where the caller meant 10 failed 42 tests.");
        sb.AppendLine("    /// </param>");
        sb.AppendLine("    public static object? CreateBoundedOptions(");
        sb.AppendLine("        global::System.Type optionsType,");
        sb.AppendLine("        global::System.Collections.Generic.IReadOnlyDictionary<string, int>? overrides = null)");
        sb.AppendLine("    {");
        sb.AppendLine("        if (optionsType is null) return null;");
        sb.AppendLine();
        if (synthesizedCount > 0)
        {
            sb.Append(synthesized);
        }
        sb.AppendLine("        var key = optionsType.IsGenericType");
        sb.AppendLine("            ? optionsType.GetGenericTypeDefinition()");
        sb.AppendLine("            : optionsType;");
        sb.AppendLine();
        sb.AppendLine("        // ONLY ANSWER FOR TYPES THIS TABLE KNOWS. Constructing whatever it is handed");
        sb.AppendLine("        // made this return boxed defaults for primitives: CreateBoundedOptions(typeof(int))");
        sb.AppendLine("        // produced 0, and the clone sweep -- which asks per CONSTRUCTOR PARAMETER type --");
        sb.AppendLine("        // used that 0 in place of the parameter's own default. MATCHA then built a");
        sb.AppendLine("        // PatchEmbeddingLayer with embeddingDim 0 and threw. Every model with an int");
        sb.AppendLine("        // constructor parameter was exposed to this.");
        sb.AppendLine("        bool known = false;");
        sb.AppendLine("        for (int i = 0; i < Knobs.Length; i++)");
        sb.AppendLine("        {");
        sb.AppendLine("            if (Knobs[i].Type != key) continue;");
        sb.AppendLine("            known = true;");
        sb.AppendLine("            break;");
        sb.AppendLine("        }");
        sb.AppendLine("        for (int i = 0; !known && i < ArrayKnobs.Length; i++)");
        sb.AppendLine("            known = ArrayKnobs[i].Type == key;");
        sb.AppendLine("        for (int i = 0; !known && i < ValueKnobs.Length; i++)");
        sb.AppendLine("            known = ValueKnobs[i].Type == key;");
        sb.AppendLine("        if (!known)");
        sb.AppendLine("        {");
        sb.AppendLine("            for (int i = 0; i < DivisibilityConstraints.Length; i++)");
        sb.AppendLine("            {");
        sb.AppendLine("                if (DivisibilityConstraints[i].Type != key) continue;");
        sb.AppendLine("                known = true;");
        sb.AppendLine("                break;");
        sb.AppendLine("            }");
        sb.AppendLine("        }");
        sb.AppendLine();
        sb.AppendLine("        if (!known) return null;");
        sb.AppendLine();
        sb.AppendLine("        object? instance;");
        sb.AppendLine("        try");
        sb.AppendLine("        {");
        sb.AppendLine("            instance = global::System.Activator.CreateInstance(optionsType);");
        sb.AppendLine("        }");
        sb.AppendLine("        catch (global::System.Exception)");
        sb.AppendLine("        {");
        sb.AppendLine("            // A type whose parameterless constructor throws under a test");
        sb.AppendLine("            // configuration is not a bounding failure; the caller falls back.");
        sb.AppendLine("            return null;");
        sb.AppendLine("        }");
        sb.AppendLine();
        sb.AppendLine("        if (instance is null) return null;");
        sb.AppendLine();
        sb.AppendLine("        ScaleInPlace(optionsType, key, instance);");
        sb.AppendLine();
        sb.AppendLine("        if (overrides is not null)");
        sb.AppendLine("        {");
        sb.AppendLine("            foreach (var pair in overrides)");
        sb.AppendLine("            {");
        sb.AppendLine("                var target = optionsType.GetProperty(");
        sb.AppendLine("                    pair.Key,");
        sb.AppendLine("                    global::System.Reflection.BindingFlags.Instance");
        sb.AppendLine("                        | global::System.Reflection.BindingFlags.Public");
        sb.AppendLine("                        | global::System.Reflection.BindingFlags.IgnoreCase);");
        sb.AppendLine("                if (target is null || !target.CanWrite) continue;");
        sb.AppendLine("                if (target.PropertyType != typeof(int)) continue;");
        sb.AppendLine("                target.SetValue(instance, pair.Value);");
        sb.AppendLine("            }");
        sb.AppendLine("        }");
        sb.AppendLine();
        sb.AppendLine("        // Restore relationships after both independent scaling and explicit overrides.");
        sb.AppendLine("        // A dimension may cross the scaling floor while its small head count does not");
        sb.AppendLine("        // (768 / 12 becomes 32 / 12), so ratio-preserving division alone is insufficient.");
        sb.AppendLine("        AlignDeclaredConstraints(optionsType, key, instance);");
        sb.AppendLine("        AlignHeadCounts(optionsType, key, instance);");
        sb.AppendLine();
        sb.AppendLine("        // NESTED OPTIONS scale with their owner. A model that carries a codec's or a detector's options (Pheme,");
        sb.AppendLine("        // SoundStorm and AudioLM a codec's, Grounded SAM 2 a Grounding DINO's) checks its own sizes against the");
        sb.AppendLine("        // nested ones: scaling only the owner made 32 codes per level meet a 1024-entry codebook, and left the");
        sb.AppendLine("        // nested network at paper scale. The nested instance is scaled IN PLACE, so whatever the owner set on it");
        sb.AppendLine("        // (MusicGen's 32 kHz EnCodec) is kept.");
        sb.AppendLine("        ScaleNested(instance, 0, new global::System.Collections.Generic.List<object> { instance });");
        sb.AppendLine();
        sb.AppendLine("        return instance;");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    private static bool IsKnown(global::System.Type key)");
        sb.AppendLine("    {");
        sb.AppendLine("        for (int i = 0; i < Knobs.Length; i++) if (Knobs[i].Type == key) return true;");
        sb.AppendLine("        for (int i = 0; i < ArrayKnobs.Length; i++) if (ArrayKnobs[i].Type == key) return true;");
        sb.AppendLine("        for (int i = 0; i < ValueKnobs.Length; i++) if (ValueKnobs[i].Type == key) return true;");
        sb.AppendLine("        for (int i = 0; i < DivisibilityConstraints.Length; i++) if (DivisibilityConstraints[i].Type == key) return true;");
        sb.AppendLine("        return false;");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    private static void ScaleNested(object owner, int depth, global::System.Collections.Generic.List<object> visited)");
        sb.AppendLine("    {");
        sb.AppendLine("        if (depth >= 3) return;");
        sb.AppendLine("        foreach (var property in owner.GetType().GetProperties(");
        sb.AppendLine("            global::System.Reflection.BindingFlags.Instance | global::System.Reflection.BindingFlags.Public))");
        sb.AppendLine("        {");
        sb.AppendLine("            if (!property.CanRead || property.GetIndexParameters().Length > 0) continue;");
        sb.AppendLine("            var declared = property.PropertyType;");
        sb.AppendLine("            if (declared.IsPrimitive || declared.IsEnum || declared.IsArray || declared == typeof(string) || declared.IsValueType) continue;");
        sb.AppendLine("            object? value;");
        sb.AppendLine("            try { value = property.GetValue(owner); }");
        sb.AppendLine("            catch (global::System.Exception) { continue; }");
        sb.AppendLine("            if (value is null) continue;");
        sb.AppendLine("            bool seen = false;");
        sb.AppendLine("            foreach (var v in visited) if (ReferenceEquals(v, value)) { seen = true; break; }");
        sb.AppendLine("            if (seen) continue;");
        sb.AppendLine("            visited.Add(value);");
        sb.AppendLine("            var type = value.GetType();");
        sb.AppendLine("            var key = type.IsGenericType ? type.GetGenericTypeDefinition() : type;");
        sb.AppendLine("            if (!IsKnown(key)) continue;");
        sb.AppendLine("            ScaleInPlace(type, key, value);");
        sb.AppendLine("            AlignDeclaredConstraints(type, key, value);");
        sb.AppendLine("            AlignHeadCounts(type, key, value);");
        sb.AppendLine("            ScaleNested(value, depth + 1, visited);");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    private static void ScaleInPlace(global::System.Type optionsType, global::System.Type key, object instance)");
        sb.AppendLine("    {");
        sb.AppendLine("        for (int i = 0; i < Knobs.Length; i++)");
        sb.AppendLine("        {");
        sb.AppendLine("            if (Knobs[i].Type != key) continue;");
        sb.AppendLine();
        sb.AppendLine("            var property = optionsType.GetProperty(Knobs[i].Property);");
        sb.AppendLine("            if (property is null || !property.CanRead || !property.CanWrite) continue;");
        sb.AppendLine("            if (property.GetValue(instance) is not int current) continue;");
        sb.AppendLine();
        sb.AppendLine("            // SCALED, not clamped. Dividing preserves the ratios between knobs, so a");
        sb.AppendLine("            // width and a head count shrink together and width % heads still divides.");
        sb.AppendLine("            // An absolute cap set them independently and broke exactly that.");
        sb.AppendLine("            var scaled = ScaleDeclaredInteger(current);");
        sb.AppendLine("            if (scaled == current) continue;");
        sb.AppendLine();
        sb.AppendLine("            property.SetValue(instance, scaled);");
        sb.AppendLine("        }");
        sb.AppendLine();
        sb.AppendLine("        // Each element of a width array scales like a scalar width. A NEW array is set: the default may be a");
        sb.AppendLine("        // shared instance, and writing into it would shrink every later default construction too.");
        sb.AppendLine("        for (int i = 0; i < ArrayKnobs.Length; i++)");
        sb.AppendLine("        {");
        sb.AppendLine("            if (ArrayKnobs[i].Type != key) continue;");
        sb.AppendLine("            var property = optionsType.GetProperty(ArrayKnobs[i].Property);");
        sb.AppendLine("            if (property is null || !property.CanRead || !property.CanWrite) continue;");
        sb.AppendLine("            if (property.GetValue(instance) is not int[] current || current.Length == 0) continue;");
        sb.AppendLine("            var scaled = new int[current.Length];");
        sb.AppendLine("            bool changed = false;");
        sb.AppendLine("            for (int j = 0; j < current.Length; j++)");
        sb.AppendLine("            {");
        sb.AppendLine("                scaled[j] = ScaleDeclaredInteger(current[j]);");
        sb.AppendLine("                changed |= scaled[j] != current[j];");
        sb.AppendLine("            }");
        sb.AppendLine("            if (changed) property.SetValue(instance, scaled);");
        sb.AppendLine("        }");
        sb.AppendLine();
        sb.AppendLine("        // A declared test-scale value replaces an unset (paper-value) setting or a larger one, never a smaller one.");
        sb.AppendLine("        for (int i = 0; i < ValueKnobs.Length; i++)");
        sb.AppendLine("        {");
        sb.AppendLine("            if (ValueKnobs[i].Type != key) continue;");
        sb.AppendLine("            var property = optionsType.GetProperty(ValueKnobs[i].Property);");
        sb.AppendLine("            if (property is null || !property.CanRead || !property.CanWrite) continue;");
        sb.AppendLine("            var current = (int?)property.GetValue(instance);");
        sb.AppendLine("            if (current is int set && set <= ValueKnobs[i].Value) continue;");
        sb.AppendLine("            property.SetValue(instance, (int?)ValueKnobs[i].Value);");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    /// <summary>");
        sb.AppendLine("    /// Shrinks head counts with the widths they split. Scaling divides widths (768 becomes 32) but leaves a");
        sb.AppendLine("    /// head count under the floor untouched (12 stays 12), so 32 / 12 no longer divides and the constructor");
        sb.AppendLine("    /// rejects the bounded options. Only types without a declared [DimensionDivisibility] were affected, which");
        sb.AppendLine("    /// was 56 models in the input-layout sweep. A head count that a scaled width no longer divides becomes the");
        sb.AppendLine("    /// greatest common divisor of itself and the widths; head counts that still divide are left alone.");
        sb.AppendLine("    /// </summary>");
        sb.AppendLine("    private static void AlignHeadCounts(global::System.Type optionsType, global::System.Type key, object instance)");
        sb.AppendLine("    {");
        sb.AppendLine("        // A type that declares its width-to-heads pairs ([DimensionDivisibility]) is aligned pair by pair in");
        sb.AppendLine("        // AlignDeclaredConstraints; relating every width to every head count here could undo that.");
        sb.AppendLine("        for (int i = 0; i < DivisibilityConstraints.Length; i++)");
        sb.AppendLine("            if (DivisibilityConstraints[i].Type == key) return;");
        sb.AppendLine(); sb.AppendLine("        var heads = new global::System.Collections.Generic.List<global::System.Reflection.PropertyInfo>();");
        sb.AppendLine("        foreach (var property in optionsType.GetProperties(global::System.Reflection.BindingFlags.Instance | global::System.Reflection.BindingFlags.Public))");
        sb.AppendLine("        {");
        sb.AppendLine("            if (property.PropertyType != typeof(int) || !property.CanRead || !property.CanWrite) continue;");
        sb.AppendLine("            if (!property.Name.EndsWith(\"Heads\", global::System.StringComparison.OrdinalIgnoreCase)) continue;");
        sb.AppendLine("            if (property.GetValue(instance) is int count && count > 1) heads.Add(property);");
        sb.AppendLine("        }");
        sb.AppendLine("        if (heads.Count == 0) return;");
        sb.AppendLine();
        sb.AppendLine("        var widths = new global::System.Collections.Generic.List<int>();");
        sb.AppendLine("        for (int i = 0; i < Knobs.Length; i++)");
        sb.AppendLine("        {");
        sb.AppendLine("            if (Knobs[i].Type != key) continue;");
        sb.AppendLine("            string name = Knobs[i].Property;");
        sb.AppendLine("            if (name.EndsWith(\"Heads\", global::System.StringComparison.OrdinalIgnoreCase)) continue;");
        sb.AppendLine("            if (name.IndexOf(\"Dim\", global::System.StringComparison.OrdinalIgnoreCase) < 0");
        sb.AppendLine("                && name.IndexOf(\"Hidden\", global::System.StringComparison.OrdinalIgnoreCase) < 0");
        sb.AppendLine("                && name.IndexOf(\"Embed\", global::System.StringComparison.OrdinalIgnoreCase) < 0");
        sb.AppendLine("                && name.IndexOf(\"Width\", global::System.StringComparison.OrdinalIgnoreCase) < 0) continue;");
        sb.AppendLine("            var property = optionsType.GetProperty(name);");
        sb.AppendLine("            if (property?.GetValue(instance) is int width && width > 0) widths.Add(width);");
        sb.AppendLine("        }");
        sb.AppendLine("        if (widths.Count == 0) return;");
        sb.AppendLine();
        sb.AppendLine("        // Only a head count that fails to divide is changed, and only to the gcd of itself and the widths, so a");
        sb.AppendLine("        // valid head count keeps the configured value.");
        sb.AppendLine("        foreach (var head in heads)");
        sb.AppendLine("        {");
        sb.AppendLine("            int count = (int)(head.GetValue(instance) ?? 1);");
        sb.AppendLine("            bool divides = true;");
        sb.AppendLine("            foreach (int width in widths) if (width % count != 0) divides = false;");
        sb.AppendLine("            if (divides) continue;");
        sb.AppendLine("            int divisor = count;");
        sb.AppendLine("            foreach (int width in widths) divisor = Gcd(divisor, width);");
        sb.AppendLine("            // Rotary position embeddings rotate dimension pairs, so they reject an odd head width; every paper");
        sb.AppendLine("            // default has even ones. Halve an even divisor until each width splits into even heads (Vevo's");
        sb.AppendLine("            // 60- and 48-wide transformers took 4 heads of 15 and 12; 2 heads of 30 and 24 build).");
        sb.AppendLine("            while (divisor > 1 && divisor % 2 == 0 && !SplitsIntoEvenHeads(widths, divisor)) divisor /= 2;");
        sb.AppendLine("            if (divisor >= 1) head.SetValue(instance, divisor);");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    private static bool SplitsIntoEvenHeads(global::System.Collections.Generic.List<int> widths, int heads)");
        sb.AppendLine("    {");
        sb.AppendLine("        foreach (int width in widths) if (width / heads % 2 != 0) return false;");
        sb.AppendLine("        return true;");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    private static int Gcd(int a, int b)");
        sb.AppendLine("    {");
        sb.AppendLine("        while (b != 0) { int t = a % b; a = b; b = t; }");
        sb.AppendLine("        return global::System.Math.Abs(a);");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    /// <summary>Checks every divisibility relationship declared for an options instance.</summary>");
        sb.AppendLine("    public static bool SatisfiesDeclaredConstraints(object? instance, out string? failure)");
        sb.AppendLine("    {");
        sb.AppendLine("        failure = null;");
        sb.AppendLine("        if (instance is null)");
        sb.AppendLine("        {");
        sb.AppendLine("            failure = \"The bounded options instance is null.\";");
        sb.AppendLine("            return false;");
        sb.AppendLine("        }");
        sb.AppendLine();
        sb.AppendLine("        var optionsType = instance.GetType();");
        sb.AppendLine("        var key = optionsType.IsGenericType ? optionsType.GetGenericTypeDefinition() : optionsType;");
        sb.AppendLine("        for (int i = 0; i < DivisibilityConstraints.Length; i++)");
        sb.AppendLine("        {");
        sb.AppendLine("            var constraint = DivisibilityConstraints[i];");
        sb.AppendLine("            if (constraint.Type != key) continue;");
        sb.AppendLine("            var dimensionProperty = optionsType.GetProperty(constraint.Dimension);");
        sb.AppendLine("            var divisorProperty = optionsType.GetProperty(constraint.Divisor);");
        sb.AppendLine("            if (dimensionProperty?.GetValue(instance) is not int dimension");
        sb.AppendLine("                || divisorProperty?.GetValue(instance) is not int divisor)");
        sb.AppendLine("            {");
        sb.AppendLine("                failure = $\"{optionsType.FullName} declares {constraint.Dimension} / {constraint.Divisor}, but both are not readable integer properties.\";");
        sb.AppendLine("                return false;");
        sb.AppendLine("            }");
        sb.AppendLine("            if (dimension <= 0 || divisor <= 0 || dimension % divisor != 0)");
        sb.AppendLine("            {");
        sb.AppendLine("                failure = $\"{optionsType.FullName}.{constraint.Dimension} ({dimension}) must be positive and divisible by {constraint.Divisor} ({divisor}).\";");
        sb.AppendLine("                return false;");
        sb.AppendLine("            }");
        sb.AppendLine("        }");
        sb.AppendLine();
        sb.AppendLine("        return true;");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    private static void AlignDeclaredConstraints(global::System.Type optionsType, global::System.Type key, object instance)");
        sb.AppendLine("    {");
        sb.AppendLine("        for (int i = 0; i < DivisibilityConstraints.Length; i++)");
        sb.AppendLine("        {");
        sb.AppendLine("            var constraint = DivisibilityConstraints[i];");
        sb.AppendLine("            if (constraint.Type != key) continue;");
        sb.AppendLine("            var dimensionProperty = optionsType.GetProperty(constraint.Dimension);");
        sb.AppendLine("            var divisorProperty = optionsType.GetProperty(constraint.Divisor);");
        sb.AppendLine("            if (dimensionProperty is null || !dimensionProperty.CanRead || !dimensionProperty.CanWrite)");
        sb.AppendLine("                continue;");
        sb.AppendLine("            if (dimensionProperty.GetValue(instance) is not int dimension");
        sb.AppendLine("                || divisorProperty?.GetValue(instance) is not int divisor)");
        sb.AppendLine("                continue;");
        sb.AppendLine("            if (dimension <= 0 || divisor <= 0 || dimension % divisor == 0) continue;");
        sb.AppendLine();
        sb.AppendLine("            int aligned = AlignDimensionToDivisor(dimension, divisor);");
        sb.AppendLine("            if (aligned == dimension) continue;");
        sb.AppendLine("            dimensionProperty.SetValue(instance, aligned);");
        sb.AppendLine("        }");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine("    /// <summary>Scales any declared integer down proportionally, using no names at all.</summary>");
        sb.AppendLine("    /// <remarks>");
        sb.AppendLine("    /// Name-based rules kept breaking: every new family invents a spelling the lists do not");
        sb.AppendLine("    /// have, and a model that takes its dimensions as plain constructor ints is not matched");
        sb.AppendLine("    /// at all -- MATCHA built at its full 1536-wide default and killed the host.");
        sb.AppendLine("    ///");
        sb.AppendLine("    /// Dividing instead of clamping needs no vocabulary and preserves RELATIONSHIPS. An");
        sb.AppendLine("    /// absolute cap sets width and head count independently and breaks width % heads == 0;");
        sb.AppendLine("    /// scaling by a common factor keeps the ratio, so 1536 wide with 12 heads becomes 48");
        sb.AppendLine("    /// wide with 12 heads and still divides. Values already small are left untouched, which");
        sb.AppendLine("    /// is what keeps head counts, channel counts and other small structural numbers intact.");
        sb.AppendLine("    /// </remarks>");
        sb.AppendLine("    public static int ScaleDeclaredInteger(int declared)");
        sb.AppendLine("        => declared <= MinimumScaled");
        sb.AppendLine("            ? declared");
        sb.AppendLine("            : global::System.Math.Max(MinimumScaled, declared / ScaleDivisor);");
        sb.AppendLine();
        sb.AppendLine("    /// <summary>Aligns a positive dimension upward to a positive architectural divisor.</summary>");
        sb.AppendLine("    public static int AlignDimensionToDivisor(int dimension, int divisor)");
        sb.AppendLine("    {");
        sb.AppendLine("        if (dimension <= 0 || divisor <= 0 || dimension % divisor == 0) return dimension;");
        sb.AppendLine("        long aligned = ((long)dimension + divisor - 1L) / divisor * divisor;");
        sb.AppendLine("        return aligned <= global::System.Int32.MaxValue ? (int)aligned : dimension;");
        sb.AppendLine("    }");
        sb.AppendLine();
        sb.AppendLine($"    private const int ScaleDivisor = {ScaleDivisor};");
        sb.AppendLine($"    private const int MinimumScaled = {MinimumScaled};");
        sb.AppendLine();
        sb.AppendLine("    private static int Override(");
        sb.AppendLine("        global::System.Collections.Generic.IReadOnlyDictionary<string, int>? overrides,");
        sb.AppendLine("        string name,");
        sb.AppendLine("        int generated)");
        sb.AppendLine("        => overrides is not null && overrides.TryGetValue(name, out var supplied)");
        sb.AppendLine("            ? supplied");
        sb.AppendLine("            : generated;");
        sb.AppendLine();
        sb.AppendLine($"    /// <summary>Options types carrying at least one generated bound: {typeCount}.</summary>");
        sb.AppendLine($"    public static int BoundedTypeCount => {typeCount};");
        sb.AppendLine();
        sb.AppendLine($"    /// <summary>Constructor-only types built from synthesized arguments: {synthesizedCount}.</summary>");
        sb.AppendLine($"    public static int SynthesizedTypeCount => {synthesizedCount};");
        sb.AppendLine();
        sb.AppendLine($"    /// <summary>Total generated knob entries: {knobCount}.</summary>");
        sb.AppendLine($"    public static int KnobCount => {knobCount};");
        sb.AppendLine();
        sb.AppendLine($"    /// <summary>Total generated divisibility relationships: {constraintCount}.</summary>");
        sb.AppendLine($"    public static int ConstraintCount => {constraintCount};");
        sb.AppendLine("}");

        context.AddSource("ModelTestScale.g.cs", sb.ToString());
    }

    /// <summary>Whether a knob may be scaled at all.</summary>
    /// <remarks>
    /// Case-INSENSITIVE on purpose. This is asked about PascalCase properties and camelCase
    /// constructor parameters alike, and an ordinal match silently skipped every synthesized
    /// constructor argument -- inputHeight never matched InputHeight, so a spatial extent meant to
    /// floor at 32 was capped to 16 and a 32x-downsampling backbone lost its spatial dims entirely.
    ///
    /// The only name knowledge left, and it is about MEANING rather than magnitude. Two kinds
    /// survive: values whose number IS the semantics (a sample rate is 16000 because audio is
    /// 16 kHz), and INVERSE knobs where shrinking increases work -- a smaller hop or patch cuts the
    /// same input into more pieces, so scaling those down is the one direction that is expensive.
    ///
    /// The count and spatial tiers that used to live here are gone. They existed to stop absolute
    /// caps from breaking relationships (width % heads) and from collapsing a downsampled input to
    /// nothing, and proportional scaling does not have either problem: ratios are preserved and
    /// anything already small is untouched.
    /// </remarks>
    private const string NotScaledAttributeName = "AiDotNet.Attributes.NotScaledAttribute";

    /// <summary>Whether a property carries [NotScaled]: a size fixed by the data it indexes (a tokenizer's vocabulary).</summary>
    private static bool IsIntOrNullableInt(ITypeSymbol type)
        => type.SpecialType == SpecialType.System_Int32
            || (type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T } nullable
                && nullable.TypeArguments[0].SpecialType == SpecialType.System_Int32);

    /// <summary>The value a [TestScaleValue] on the property (or one it overrides) declares, if any.</summary>
    private static int? DeclaredTestScaleValue(IPropertySymbol property)
    {
        if (IsMarkedNotScaled(property)) return null;
        for (var p = property; p is not null; p = p.OverriddenProperty)
        {
            foreach (var attribute in p.GetAttributes())
            {
                if (attribute.AttributeClass?.ToDisplayString() != TestScaleValueAttributeName) continue;
                if (attribute.ConstructorArguments.Length == 1 && attribute.ConstructorArguments[0].Value is int value && value > 0)
                    return value;
            }
        }
        return null;
    }

    private static bool IsMarkedNotScaled(IPropertySymbol property)
    {
        for (var p = property; p is not null; p = p.OverriddenProperty)
        {
            foreach (var attribute in p.GetAttributes())
                if (attribute.AttributeClass?.ToDisplayString() == NotScaledAttributeName) return true;
        }
        return false;
    }

    /// <summary>Whether the options type (or a base) carries a class-level [NotScaled("Property", reason)] naming it.</summary>
    private static bool ClassExemptsFromScaling(INamedTypeSymbol type, string propertyName)
    {
        for (var walk = type; walk is not null; walk = walk.BaseType)
        {
            foreach (var attribute in walk.GetAttributes())
            {
                if (attribute.AttributeClass?.ToDisplayString() != NotScaledAttributeName) continue;
                if (attribute.ConstructorArguments.Length == 2
                    && attribute.ConstructorArguments[0].Value is string named
                    && string.Equals(named, propertyName, System.StringComparison.Ordinal))
                    return true;
            }
        }
        return false;
    }

    /// <summary>Whether an int[] property's name says it holds widths (channels, dimensions, filters).</summary>
    private static bool NamesAWidth(string propertyName)
    {
        foreach (var word in new[] { "Channel", "Dim", "Width", "Filter", "Hidden" })
        {
            if (propertyName.IndexOf(word, System.StringComparison.OrdinalIgnoreCase) >= 0)
                return true;
        }

        return false;
    }

    private static bool IsScalable(string propertyName)
    {
        foreach (var fixedName in SemanticallyFixed)
        {
            if (propertyName.IndexOf(fixedName, System.StringComparison.OrdinalIgnoreCase) >= 0)
                return false;
        }

        return true;
    }
}
