using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Reads the IL of an assembly to find where layers are built relative to
/// <see cref="LayerInitializationSeedScope"/>: which types build a layer before arming the scope ("builders"), which
/// methods run while a model's own sequence is armed, and whether every place a builder is constructed is one of them.
/// </summary>
/// <remarks>
/// A method runs armed when it is reached from the constructor of a type that arms the scope (a
/// <see cref="NeuralNetworkBase{T}"/>, or any type whose constructor resets the scope before its first layer), from a
/// method that resets or resumes the scope, or from a delegate handed to a method that resumes it (the
/// <c>BuildFromConstructionSequence</c> pattern). Calls are followed in IL order through the type's own chain (virtual
/// calls dispatched to the analysed type's override), statics, constructors and lambdas of the analysed assembly.
/// </remarks>
internal sealed class SeedScopeAnalysis
{
    private const int MaxDepth = 12;
    private const string ResetMarker = "\0reset";
    private const BindingFlags All =
        BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    private static readonly Dictionary<short, OpCode> OpCodesByValue = typeof(OpCodes)
        .GetFields(BindingFlags.Public | BindingFlags.Static)
        .Select(f => (OpCode)f.GetValue(null)!)
        .ToDictionary(o => o.Value);

    private readonly Module _module;
    private readonly Type _layerInterface = typeof(ILayer<>);
    private readonly Type _networkBase = typeof(NeuralNetworkBase<>);
    private readonly Type _scope = typeof(LayerInitializationSeedScope);
    private readonly Dictionary<(Module, int), (OpCode OpCode, int Token)[]> _instructions = new();
    private readonly Dictionary<((Module, int), int), MethodBase?> _resolved = new();
    private readonly Dictionary<Type, bool> _isLayer = new();
    private readonly Dictionary<((Module, int), Type), string?> _firstEvents = new();
    private readonly Dictionary<Type, bool> _arms = new();
    private readonly Dictionary<(Module, int), List<MethodBase>> _callers = new();
    private readonly HashSet<(Module, int)> _armed = new();
    private readonly HashSet<(Module, int)> _delegatesRunArmed = new();
    private readonly Dictionary<Type, List<MethodBase>> _sites = new();
    private readonly Type[] _concrete;

    public SeedScopeAnalysis(Assembly assembly, Func<Type, bool>? include = null)
    {
        _module = assembly.ManifestModule;
        Types = LoadableTypes(assembly).Where(t => include is null || include(t)).ToArray();
        _concrete = Types.Where(t => t.IsClass && !IsGenerated(t)).ToArray();
        Builders = new HashSet<Type>(_concrete.Where(IsBuilder));
        IndexCalls();
        MarkArmed();
        foreach (var builder in Builders) _sites[builder] = new List<MethodBase>();
        foreach (var method in Types.SelectMany(Methods))
        {
            foreach (var (opCode, token) in Instructions(method))
            {
                if (opCode != OpCodes.Newobj || Resolve(method, token) is not { DeclaringType: { } built }) continue;
                if (_sites.TryGetValue(Definition(built), out var sites)
                    && (Owner(method.DeclaringType!) != Definition(built) || method.IsStatic))
                    sites.Add(method);
            }
        }
    }

    public Type[] Types { get; }

    /// <summary>Concrete non-layer, non-network classes some constructor of which builds a layer before arming the scope.</summary>
    public HashSet<Type> Builders { get; }

    /// <summary>The first layer <paramref name="constructor"/> builds before a reset, or null when it resets first.</summary>
    public string? FirstLayerBeforeScopeReset(ConstructorInfo constructor)
    {
        var first = FirstEvent(constructor, constructor.DeclaringType!);
        return first == ResetMarker ? null : first;
    }

    /// <summary>
    /// Every place <paramref name="builder"/> is constructed that does not run armed, named by the entry point that
    /// reaches it; "never constructed" when nothing in the assembly builds it.
    /// </summary>
    public IReadOnlyList<string> UnarmedConstructionSites(Type builder)
    {
        var problems = new List<string>();
        var sites = _sites[Definition(builder)];
        if (sites.Count == 0) problems.Add("never constructed in the assembly");
        foreach (var site in sites)
        {
            string? problem = SiteProblem(site, 0, new HashSet<(Module, int)>());
            if (problem is not null) problems.Add($"built in {Name(site)}, {problem}");
        }

        return problems.Distinct().ToList();
    }

    private string? SiteProblem(MethodBase method, int depth, HashSet<(Module, int)> path)
    {
        var key = Key(method);
        if (_armed.Contains(key) || _delegatesRunArmed.Contains(key)) return null;
        if (IsLayer(Owner(method.DeclaringType!))) return null; // a layer's children take the seeds the layer takes
        if (IsLayerFactory(method)) return null;
        if (depth > MaxDepth || !path.Add(key)) return null;
        var callers = CallersOf(method);
        if (callers.Count == 0) return $"reached from {Name(method)}, which no armed construction calls";
        foreach (var caller in callers)
        {
            string? problem = SiteProblem(caller, depth + 1, path);
            if (problem is not null) return problem;
        }

        return null;
    }

    // A public static method returning layers: every layer it builds goes to the caller, and the network the caller
    // hands them to re-seeds caller-built layers from its own seed (NeuralNetworkBase.SeedCallerBuiltLayers)
    private bool IsLayerFactory(MethodBase method) =>
        method is MethodInfo { IsStatic: true, IsPublic: true } info && info.DeclaringType is { IsPublic: true }
        && info.ReturnType.IsGenericType && info.ReturnType.GetGenericTypeDefinition() == typeof(IEnumerable<>)
        && info.ReturnType.GetGenericArguments()[0] is { } element
        && (element.IsGenericType && element.GetGenericTypeDefinition() == _layerInterface || IsLayer(element));

    private List<MethodBase> CallersOf(MethodBase method)
    {
        var keys = new List<(Module, int)> { Key(method) };
        var declaring = method.DeclaringType!;
        bool iterator = IsGenerated(declaring) && method.Name == "MoveNext";
        if (iterator) keys.AddRange(declaring.GetConstructors(All).Select(Key));
        if (method is MethodInfo { IsVirtual: true } virtualMethod)
        {
            keys.Add(Key(virtualMethod.GetBaseDefinition()));
            foreach (var contract in declaring.GetInterfaces())
            {
                InterfaceMapping map;
                try { map = declaring.GetInterfaceMap(contract); }
                catch (ArgumentException) { continue; }
                for (int i = 0; i < map.TargetMethods.Length; i++)
                    if (Key(map.TargetMethods[i]) == Key(virtualMethod)) keys.Add(Key(map.InterfaceMethods[i]));
            }
        }

        // An iterator's GetEnumerator re-creates it; only the method that started it is a real caller
        return keys.SelectMany(k => _callers.TryGetValue(k, out var list) ? list : new List<MethodBase>())
            .Where(c => !(iterator && c.DeclaringType == declaring)).Distinct().ToList();
    }

    private void IndexCalls()
    {
        foreach (var method in Types.SelectMany(Methods))
        {
            var pendingDelegates = new List<MethodBase>();
            foreach (var (opCode, token) in Instructions(method))
            {
                bool loadsFunction = opCode == OpCodes.Ldftn || opCode == OpCodes.Ldvirtftn;
                if (!loadsFunction && opCode != OpCodes.Call && opCode != OpCodes.Callvirt && opCode != OpCodes.Newobj) continue;
                var callee = Resolve(method, token);
                if (callee?.DeclaringType is null || callee.Module != _module) continue;
                if (!_callers.TryGetValue(Key(callee), out var list)) _callers[Key(callee)] = list = new List<MethodBase>();
                list.Add(method);
                if (loadsFunction)
                {
                    pendingDelegates.Add(callee);
                }
                else if (opCode != OpCodes.Newobj && pendingDelegates.Count > 0)
                {
                    // A delegate handed to a method that resumes the scope runs armed (BuildFromConstructionSequence)
                    if (CallsScope(callee, "ResumeSequence")) foreach (var d in pendingDelegates) _delegatesRunArmed.Add(Key(d));
                    pendingDelegates.Clear();
                }
            }
        }
    }

    private void MarkArmed()
    {
        foreach (var type in _concrete.Where(t => !t.IsAbstract && !IsLayer(t) && Arms(t)))
            ReachFrom(type.GetConstructors(All), type);
        foreach (var method in Types.SelectMany(Methods))
        {
            bool armsItself = CallsScope(method, "ResumeSequence") || CallsScope(method, "ResetForModelConstruction");
            if (!armsItself && !_delegatesRunArmed.Contains(Key(method))) continue;
            var owner = Owner(method.DeclaringType!);
            foreach (var root in owner.IsAbstract ? _concrete.Where(t => !t.IsAbstract && Derives(t, owner)) : new[] { owner })
                ReachFrom(new[] { method }, root);
        }
    }

    private void ReachFrom(IEnumerable<MethodBase> starts, Type root)
    {
        var seen = new HashSet<(Module, int)>();
        var queue = new Queue<(MethodBase Method, int Depth)>(starts.Select(s => (s, 0)));
        while (queue.Count > 0)
        {
            var (method, depth) = queue.Dequeue();
            if (depth > MaxDepth || !seen.Add(Key(method))) continue;
            _armed.Add(Key(method));
            foreach (var (opCode, token) in Instructions(method))
            {
                var callee = Followed(method, opCode, token, root, includeFunctions: true);
                if (callee is null) continue;
                // A component built here runs its own constructor armed as well
                queue.Enqueue((callee, depth + 1));
            }
        }
    }

    private bool IsBuilder(Type type) =>
        !type.IsAbstract && !IsLayer(type) && !Derives(type, _networkBase)
        && type.GetConstructors(All).Any(c => FirstLayerBeforeScopeReset(c) is not null);

    private bool Arms(Type type)
    {
        if (_arms.TryGetValue(type, out bool arms)) return arms;
        arms = Derives(type, _networkBase) || IsLayer(type)
               || (!Builders.Contains(type) && type.GetConstructors(All).Any(c => FirstEvent(c, type) == ResetMarker));
        _arms[type] = arms;
        return arms;
    }

    // ResetMarker when a reset comes first, a layer type name when a layer does, null when neither is reached
    private string? FirstEvent(MethodBase method, Type root)
    {
        var memo = (Key(method), Definition(root));
        if (_firstEvents.TryGetValue(memo, out var cached)) return cached;
        var result = FirstEvent(method, root, 0, new HashSet<(Module, int)>());
        _firstEvents[memo] = result;
        return result;
    }

    private string? FirstEvent(MethodBase method, Type root, int depth, HashSet<(Module, int)> onPath)
    {
        if (depth > MaxDepth || !onPath.Add(Key(method))) return null;
        try
        {
            foreach (var (opCode, token) in Instructions(method))
            {
                if (opCode == OpCodes.Call || opCode == OpCodes.Newobj || opCode == OpCodes.Callvirt)
                {
                    var callee = Resolve(method, token);
                    if (callee?.DeclaringType is null) continue;
                    if (callee.DeclaringType == _scope && callee.Name == "ResetForModelConstruction") return ResetMarker;
                    if (opCode == OpCodes.Newobj && IsLayer(callee.DeclaringType)) return Definition(callee.DeclaringType).Name;
                }

                var followed = Followed(method, opCode, token, root, includeFunctions: true);
                if (followed is null) continue;
                var nested = FirstEvent(followed, root, depth + 1, onPath);
                if (nested is not null) return nested;
            }

            return null;
        }
        finally
        {
            onPath.Remove(Key(method));
        }
    }

    // The callee construction runs into, if any: constructors (own chain or a component being built), statics, the
    // root's own instance methods (virtual calls dispatched to the root's override) and lambdas loaded as delegates.
    private MethodBase? Followed(MethodBase method, OpCode opCode, int token, Type root, bool includeFunctions)
    {
        bool loadsFunction = opCode == OpCodes.Ldftn || opCode == OpCodes.Ldvirtftn;
        if (!(opCode == OpCodes.Call || opCode == OpCodes.Callvirt || opCode == OpCodes.Newobj || includeFunctions && loadsFunction))
            return null;
        var callee = Resolve(method, token);
        if (callee?.DeclaringType is null || callee.Module != _module) return null;
        // A delegate is followed when it is a lambda or local function, or a method group of the root's own chain
        if (loadsFunction && !(IsGenerated(callee.DeclaringType) || callee.Name.Contains("<") || InChain(root, callee.DeclaringType)))
            return null;
        if (opCode == OpCodes.Callvirt || opCode == OpCodes.Ldvirtftn) callee = Dispatch(callee, root);
        if (callee.IsConstructor || callee.IsStatic) return IsLayer(callee.DeclaringType!) ? null : callee;
        var declaring = Definition(callee.DeclaringType!);
        if (InChain(root, declaring)) return callee;
        if (declaring.DeclaringType is { } outer && InChain(root, outer)) return callee;
        return null;
    }

    private static MethodBase Dispatch(MethodBase callee, Type root)
    {
        if (callee is not MethodInfo { IsVirtual: true, IsStatic: false } virtualMethod) return callee;
        var baseDefinition = virtualMethod.GetBaseDefinition();
        for (var t = root; t is not null; t = t.BaseType)
        {
            var match = t.GetMethods(All).FirstOrDefault(m => m.Name == virtualMethod.Name
                && Key(m.GetBaseDefinition()) == Key(baseDefinition));
            if (match is not null) return match;
        }

        return callee;
    }

    private bool CallsScope(MethodBase method, string name) =>
        Instructions(method).Any(i => (i.OpCode == OpCodes.Call || i.OpCode == OpCodes.Callvirt)
                                      && Resolve(method, i.Token) is { } c && c.DeclaringType == _scope && c.Name == name);

    private bool IsLayer(Type type)
    {
        var definition = Definition(type);
        if (_isLayer.TryGetValue(definition, out bool isLayer)) return isLayer;
        isLayer = definition.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == _layerInterface);
        _isLayer[definition] = isLayer;
        return isLayer;
    }

    private MethodBase? Resolve(MethodBase method, int token)
    {
        var memo = (Key(method), token);
        if (_resolved.TryGetValue(memo, out var cached)) return cached;
        MethodBase? resolved;
        try
        {
            var declaring = method.DeclaringType;
            resolved = method.Module.ResolveMethod(token,
                declaring is { IsGenericType: true } ? declaring.GetGenericArguments() : null,
                method.IsGenericMethod ? method.GetGenericArguments() : null);
        }
        catch (Exception e) when (e is ArgumentException or BadImageFormatException or TypeLoadException
                                      or System.IO.FileNotFoundException)
        {
            resolved = null;
        }

        _resolved[memo] = resolved;
        return resolved;
    }

    private (OpCode OpCode, int Token)[] Instructions(MethodBase method)
    {
        var key = Key(method);
        if (_instructions.TryGetValue(key, out var cached)) return cached;
        var list = new List<(OpCode, int)>();
        byte[]? il;
        try { il = method.GetMethodBody()?.GetILAsByteArray(); }
        catch (Exception e) when (e is InvalidOperationException or BadImageFormatException) { il = null; }

        int i = 0;
        while (il is not null && i < il.Length)
        {
            short value = il[i++];
            if (value == 0xFE) value = (short)(0xFE00 | il[i++]);
            if (!OpCodesByValue.TryGetValue(value, out var opCode)) break;
            int size = opCode.OperandType switch
            {
                OperandType.InlineNone => 0,
                OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                OperandType.InlineVar => 2,
                OperandType.InlineI8 or OperandType.InlineR => 8,
                OperandType.InlineSwitch => 4 + 4 * BitConverter.ToInt32(il, i),
                _ => 4
            };
            int token = size == 4 && opCode.OperandType != OperandType.InlineSwitch ? BitConverter.ToInt32(il, i) : 0;
            i += size;
            list.Add((opCode, token));
        }

        var result = list.ToArray();
        _instructions[key] = result;
        return result;
    }

    private static IEnumerable<MethodBase> Methods(Type type)
    {
        try
        {
            return type.GetMethods(All).Cast<MethodBase>().Concat(type.GetConstructors(All)).ToArray();
        }
        catch (Exception e) when (e is TypeLoadException or System.IO.FileNotFoundException)
        {
            return Array.Empty<MethodBase>();
        }
    }

    private static bool InChain(Type root, Type type)
    {
        var definition = Definition(type);
        for (var t = root; t is not null; t = t.BaseType)
            if (Definition(t) == definition) return true;
        return false;
    }

    private static bool Derives(Type type, Type genericBase) => InChain(type, genericBase);

    private static bool IsGenerated(Type type) => type.Name.Contains("<");

    private static Type Owner(Type type)
    {
        while (type.DeclaringType is not null && IsGenerated(type)) type = type.DeclaringType;
        return Definition(type);
    }

    private static Type Definition(Type type) => type.IsGenericType ? type.GetGenericTypeDefinition() : type;

    private static (Module, int) Key(MethodBase method) => (method.Module, method.MetadataToken);

    private static string Name(MethodBase method) => $"{Owner(method.DeclaringType!).Name}.{method.Name}";

    private static Type[] LoadableTypes(Assembly assembly)
    {
        try { return assembly.GetTypes(); }
        catch (ReflectionTypeLoadException e) { return e.Types.Where(t => t is not null).ToArray()!; }
    }
}
