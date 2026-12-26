using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;
using System.Text.RegularExpressions;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;

namespace AiDotNet.Generators;

/// <summary>
/// Forbids a default that is explained by one of our own tests or by a test time limit (ADNDEFAULT001).
/// </summary>
/// <remarks>
/// <para>
/// A model once trained with AMSGrad at half the usual rate because a generated check passed that way. Users got the
/// weaker model, and nothing showed it. A default comes from the paper or the reference implementation; when a test
/// disagrees with it, the test or the model is wrong.
/// </para>
/// <para>
/// The rule reads a comment only where a default is set: a property, field or constant with an initializer, a
/// parameter default, a method that supplies the default optimizer or options, and a statement or argument that builds
/// an options, optimizer, scheduler or config object. A comment that names a test beside any other code is not reported.
/// </para>
/// <para>
/// Existing occurrences are counted per member in <c>TestJustifiedDefaultBaseline.txt</c>, one
/// <c>count&lt;TAB&gt;member</c> line each, which may only shrink (ADNDEFAULT002).
/// </para>
/// </remarks>
[DiagnosticAnalyzer(LanguageNames.CSharp)]
public sealed class TestJustifiedDefaultAnalyzer : DiagnosticAnalyzer
{
    internal const string BaselineFile = "TestJustifiedDefaultBaseline.txt";

    internal static readonly DiagnosticDescriptor TestJustifiedDefault = new(
        "ADNDEFAULT001", "A default is explained by a test",
        "The default set in {0} is explained by a test ('{1}'). Use the value of the paper or the reference "
        + "implementation and name that source; if a test then fails, repair the model or the test.",
        "AiDotNet.PaperFidelity", DiagnosticSeverity.Error, isEnabledByDefault: true,
        description: "Users get the default, not the test. Existing occurrences are counted in " + BaselineFile
                     + ", which may only shrink.");

    internal static readonly DiagnosticDescriptor BaselineChanged = new(
        "ADNDEFAULT002", "Test-justified default baseline must shrink",
        "{0}",
        "AiDotNet.PaperFidelity", DiagnosticSeverity.Error, isEnabledByDefault: true,
        description: BaselineFile + " is an exact, shrink-only inventory of the test-justified defaults that existed "
                     + "when the rule was introduced.");

    // Names of our checks, and the ways a comment refers to them or to their time limit.
    private static readonly Regex TestReference = new(
        @"\w+_Should[A-Z]\w*"
        + @"|\b\w+_(?:AnswersLikeTheOriginal|HaveASource|ReachesTheCompiledStep)\b"
        + @"|\b[A-Z]\w+(?:Tests|TestBase)\b"
        + @"|\b(?:MoreData|ScaledInput|DifferentInputs|LossStrictlyDecreases\w*|TrainingError)\b"
        + @"|\b(?i:unit|integration|generated|scaffold|scaffolded|model-family|invariant|conformance|memorization|training)[ -](?i:tests?|probes?|fixtures?|invariants?)\b"
        + @"|\b(?i:xunit|test|CI|shard)(?:'s)?[ -](?i:gate|budget|time ?-?outs?|time[ -]limits?|harness)\b"
        + @"|\b[0-9]+[ -]?(?:s|sec|seconds?)[ -](?:gate|budget|time ?-?out)\b",
        RegexOptions.CultureInvariant);

    private static readonly string[] SettingTypeSuffixes = { "Options", "Optimizer", "Scheduler", "Config", "Configuration" };

    /// <inheritdoc/>
    public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics =>
        ImmutableArray.Create(TestJustifiedDefault, BaselineChanged);

    /// <inheritdoc/>
    public override void Initialize(AnalysisContext context)
    {
        context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
        context.EnableConcurrentExecution();
        context.RegisterCompilationStartAction(start =>
        {
            // The same scope as the element-wise gate: the library itself, once, on the newest framework.
            if (!ElementWiseAnalyzer.IsGatedCompilation(start.Compilation, start.Options)) return;

            var baseline = ElementWiseAnalyzer.LoadBaseline(start.Options, BaselineFile, start.CancellationToken);
            var found = new ConcurrentBag<(string Key, Diagnostic Diagnostic)>();
            start.RegisterSemanticModelAction(tree =>
            {
                foreach (var hit in Find(tree.SemanticModel.SyntaxTree.GetRoot(tree.CancellationToken), tree.SemanticModel))
                    found.Add((hit.Member, Diagnostic.Create(TestJustifiedDefault, hit.Location, hit.Member, hit.Reference)));
            });

            start.RegisterCompilationEndAction(end =>
            {
                var counts = found.GroupBy(f => f.Key, StringComparer.Ordinal)
                    .ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
                foreach (var (key, diagnostic) in found)
                    if (!baseline.TryGetValue(key, out int allowed) || counts[key] > allowed) end.ReportDiagnostic(diagnostic);

                foreach (var entry in baseline)
                {
                    int now = counts.TryGetValue(entry.Key, out int n) ? n : 0;
                    if (now >= entry.Value) continue;
                    string message = now == 0
                        ? $"{BaselineFile} lists '{entry.Key}' ({entry.Value}), which no longer has any; remove its line."
                        : $"{BaselineFile} lists '{entry.Key}' at {entry.Value}, which now has {now}; lower it to {now}.";
                    end.ReportDiagnostic(Diagnostic.Create(BaselineChanged, Location.None, message));
                }
            });
        });
    }

    /// <summary>Every place in a file where a default is set beside a comment that names a test, once per place.</summary>
    private static IEnumerable<(string Member, Location Location, string Reference)> Find(SyntaxNode root, SemanticModel model)
    {
        var reported = new HashSet<SyntaxNode>();
        foreach (var trivia in root.DescendantTrivia())
        {
            if (!IsComment(trivia)) continue;
            var match = TestReference.Match(trivia.ToFullString());
            if (!match.Success) continue;
            var target = Target(trivia);
            if (target is null || !SetsDefault(target, model) && !IntroducesSettings(trivia, target) || IsForTestsOrHasASource(target) || !reported.Add(target)) continue;
            yield return (MemberName(target), trivia.GetLocation(), match.Value);
        }
    }

    /// <summary>
    /// A property that configures the generated tests (LayerPropertyAttribute.TestInputShape) speaks of them by design, and a
    /// value with [PaperDefault(..., Source = "...")] states its source; its comment may tell what the wrong value cost.
    /// </summary>
    private static bool IsForTestsOrHasASource(SyntaxNode target)
    {
        if (target.AncestorsAndSelf().OfType<PropertyDeclarationSyntax>().FirstOrDefault() is not { } property) return false;
        return property.Identifier.ValueText.StartsWith("Test", StringComparison.Ordinal)
                && property.Parent is ClassDeclarationSyntax { Identifier.ValueText: "LayerPropertyAttribute" }
            || property.AttributeLists.SelectMany(list => list.Attributes).Any(attribute =>
                attribute.Name.ToString().Split('.').Last() is "PaperDefault" or "PaperDefaultAttribute"
                && attribute.ArgumentList is { } arguments
                && arguments.Arguments.Any(argument => argument.NameEquals?.Name.Identifier.ValueText == "Source"));
    }

    private static bool IsComment(SyntaxTrivia trivia) => trivia.Kind() is SyntaxKind.SingleLineCommentTrivia
        or SyntaxKind.MultiLineCommentTrivia or SyntaxKind.SingleLineDocumentationCommentTrivia
        or SyntaxKind.MultiLineDocumentationCommentTrivia;

    /// <summary>The code a comment belongs to: what starts right after it, or what it follows on the same line.</summary>
    private static SyntaxNode? Target(SyntaxTrivia trivia)
    {
        var token = trivia.Token;
        bool leading = trivia.SpanStart < token.SpanStart;
        if (!leading && token.Kind() is SyntaxKind.CommaToken or SyntaxKind.SemicolonToken or SyntaxKind.CloseBraceToken)
            token = token.GetPreviousToken();
        if (token.Parent is null) return null;
        // After a signature's closing parenthesis, the comment speaks of the default values inside it.
        if (!leading && token.Parent is ParameterListSyntax signature && token == signature.CloseParenToken
            && signature.Parameters.LastOrDefault(p => p.Default is { } value && IsNumberOrSettings(value.Value)) is { } parameter)
            return parameter;

        var units = token.Parent.AncestorsAndSelf().Where(IsUnit).ToList();
        // A comment above a member or statement is about all of it; one inside an expression is about the smallest part.
        return (leading ? units.LastOrDefault(unit => unit.GetFirstToken() == token) : null) ?? units.FirstOrDefault();
    }

    private static bool IsUnit(SyntaxNode node) => node switch
    {
        BaseTypeDeclarationSyntax or BaseNamespaceDeclarationSyntax or BlockSyntax => false,
        MemberDeclarationSyntax or StatementSyntax or ParameterSyntax or ArgumentSyntax or ConstructorInitializerSyntax => true,
        AssignmentExpressionSyntax assignment => assignment.Parent is InitializerExpressionSyntax,
        _ => false,
    };

    /// <summary>
    /// A plain comment above a constructor that builds settings is about them. A documentation comment there describes every
    /// parameter, and one behind the last statement whatever the body did, so neither tells which value a test decided.
    /// </summary>
    private static bool IntroducesSettings(SyntaxTrivia trivia, SyntaxNode target)
        => target is ConstructorDeclarationSyntax constructor && trivia.Token == constructor.GetFirstToken()
            && trivia.Kind() is SyntaxKind.SingleLineCommentTrivia or SyntaxKind.MultiLineCommentTrivia && BuildsSettings(constructor);

    private static bool SetsDefault(SyntaxNode target, SemanticModel model)
    {
        switch (target)
        {
            case BaseFieldDeclarationSyntax field:
                return field.Declaration.Variables.Any(v => v.Initializer is { } value && IsSettingValue(value.Value));
            case PropertyDeclarationSyntax property:
                return property.Initializer is { } initializer && IsSettingValue(initializer.Value)
                    || property.ExpressionBody is { } body && IsSettingValue(body.Expression);
            case ParameterSyntax parameter:
                return parameter.Default is { } fallback && IsSettingValue(fallback.Value);
            case ConstructorDeclarationSyntax constructor:
                return constructor.ParameterList.Parameters.Any(p => p.Default is { } value && IsNumber(value.Value));
            case MethodDeclarationSyntax method:
                return method.Identifier.ValueText.IndexOf("Default", StringComparison.Ordinal) >= 0
                        && BuildsSettings(method)
                    || method.Identifier.ValueText.EndsWith("Optimizer", StringComparison.Ordinal) && BuildsSettings(method);
            case AssignmentExpressionSyntax assignment:
                return assignment.Parent?.Parent is BaseObjectCreationExpressionSyntax creation && IsSettingsCreation(creation)
                    || BuildsSettings(assignment.Right);
            case ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax set } statement:
                return BuildsSettings(set.Right)
                    || StatesAValue(set.Right, model) && statement.FirstAncestorOrSelf<ConstructorDeclarationSyntax>() is not null;
            case LocalDeclarationStatementSyntax { IsConst: true } constant:
                return constant.Declaration.Variables.Any(v => v.Initializer is { } value && StatesAValue(value.Value, model));
            case LocalDeclarationStatementSyntax or ReturnStatementSyntax or IfStatementSyntax or ArgumentSyntax
                or ConstructorInitializerSyntax or ExpressionStatementSyntax:
                return BuildsSettings(target);
            default:
                return false;
        }
    }

    private static bool IsSettingValue(ExpressionSyntax value)
        => value is LiteralExpressionSyntax or MemberAccessExpressionSyntax || IsNumber(value) || BuildsSettings(value);

    /// <summary>
    /// A value written out in a statement: a number, text, a truth value or a named constant such as
    /// <c>OptimizerKind.Sgd</c>. Null resets a field, and <c>options.Rate</c> or <c>Settings.Rate</c> copies a value that is set elsewhere.
    /// </summary>
    private static bool StatesAValue(ExpressionSyntax value, SemanticModel model) => value switch
    {
        LiteralExpressionSyntax literal => !literal.IsKind(SyntaxKind.NullLiteralExpression),
        MemberAccessExpressionSyntax member => model.GetSymbolInfo(member).Symbol is IFieldSymbol { IsConst: true } or IFieldSymbol { IsStatic: true, IsReadOnly: true },
        _ => IsNumber(value),
    };

    private static bool IsNumberOrSettings(ExpressionSyntax value) => IsNumber(value) || BuildsSettings(value);

    private static bool IsNumber(ExpressionSyntax value) => value switch
    {
        LiteralExpressionSyntax literal => literal.IsKind(SyntaxKind.NumericLiteralExpression),
        ParenthesizedExpressionSyntax parentheses => IsNumber(parentheses.Expression),
        PrefixUnaryExpressionSyntax unary => IsNumber(unary.Operand),
        CastExpressionSyntax cast => IsNumber(cast.Expression),
        BinaryExpressionSyntax binary => IsNumber(binary.Left) && IsNumber(binary.Right),
        _ => false,
    };

    private static bool BuildsSettings(SyntaxNode node)
        => node.DescendantNodesAndSelf().OfType<BaseObjectCreationExpressionSyntax>().Any(IsSettingsCreation);

    private static bool IsSettingsCreation(BaseObjectCreationExpressionSyntax creation)
    {
        // A target-typed new() takes its type from the declaration around it. Where the syntax does not state one (an
        // assignment, an argument), the statement around it decides.
        var type = creation is ObjectCreationExpressionSyntax named ? named.Type : DeclaredType(creation);
        if (type is NullableTypeSyntax nullable) type = nullable.ElementType;
        if (type is QualifiedNameSyntax qualified) type = qualified.Right;
        return type is SimpleNameSyntax name
            && SettingTypeSuffixes.Any(suffix => name.Identifier.ValueText.EndsWith(suffix, StringComparison.Ordinal));
    }

    /// <summary>The type written in the declaration that a target-typed <c>new()</c> gives its value to, if there is one.</summary>
    private static TypeSyntax? DeclaredType(ExpressionSyntax creation) => creation.Parent switch
    {
        EqualsValueClauseSyntax { Parent: VariableDeclaratorSyntax { Parent: VariableDeclarationSyntax variable } } => variable.Type,
        EqualsValueClauseSyntax { Parent: PropertyDeclarationSyntax property } => property.Type,
        EqualsValueClauseSyntax { Parent: ParameterSyntax parameter } => parameter.Type,
        ArrowExpressionClauseSyntax { Parent: PropertyDeclarationSyntax property } => property.Type,
        ArrowExpressionClauseSyntax { Parent: MethodDeclarationSyntax method } => method.ReturnType,
        ReturnStatementSyntax statement => statement.FirstAncestorOrSelf<MethodDeclarationSyntax>()?.ReturnType,
        _ => null,
    };

    /// <summary>Namespace, types and member around a node, for example <c>AiDotNet.NeuralNetworks.GRUNeuralNetwork.ctor</c>.</summary>
    private static string MemberName(SyntaxNode node)
    {
        var parts = new List<string>();
        foreach (var ancestor in node.AncestorsAndSelf())
        {
            string? part = ancestor switch
            {
                BaseNamespaceDeclarationSyntax ns => ns.Name.ToString(),
                TypeDeclarationSyntax type => type.Identifier.ValueText
                    + (type.TypeParameterList is { } generic ? "`" + generic.Parameters.Count : string.Empty),
                BaseTypeDeclarationSyntax type => type.Identifier.ValueText,
                ConstructorDeclarationSyntax => "ctor",
                MethodDeclarationSyntax method => method.Identifier.ValueText,
                PropertyDeclarationSyntax property => property.Identifier.ValueText,
                BaseFieldDeclarationSyntax field => string.Join(",", field.Declaration.Variables.Select(v => v.Identifier.ValueText)),
                _ => null,
            };
            if (part is not null) parts.Add(part);
        }

        parts.Reverse();
        return string.Join(".", parts);
    }
}
