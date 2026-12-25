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
/// <see cref="LayerInitializationSeedScope"/>: which types build a layer before arming the scope ("builders"), and
/// whether every call path that constructs a builder reaches it while a model's own sequence is armed.
/// </summary>
/// <remarks>
/// Each method's IL is walked along its branches (exception handlers and finally blocks included), so a reset or a
/// resume counts only on the paths that run it. A call path is armed from the point a method resets or resumes the
/// scope until it restores it, through the rest of a constructor once a base constructor that resets on every path has
/// run (a <see cref="NeuralNetworkBase{T}"/>), and inside a delegate handed to a method that invokes it only while its
/// resumed sequence is armed (the <c>BuildFromConstructionSequence</c> pattern). Calls are followed through the type's
/// own chain (virtual calls dispatched to the analysed type's override), statics, constructors and lambdas of the
/// analysed assembly. A walk cut off deeper than <see cref="MaxDepth"/> calls reports itself incomplete, never safe.
/// </remarks>
internal sealed class SeedScopeAnalysis
{
    // Deep enough for the library's reflection cloner (options copy constructors run through it); a walk cut off
    // deeper is reported incomplete, never safe
    public const int MaxDepth = 24;

    public static readonly string IncompleteMessage =
        $"an unexplored call chain deeper than {MaxDepth} calls (the analysis is incomplete)";

    private const int Unarmed = 0;
    private const int Armed = 1;
    private const int StopPath = -1;
    private const int StopWalk = -2;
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
    private readonly Dictionary<(Module, int), Body> _bodies = new();
    private readonly Dictionary<((Module, int), int), MethodBase?> _resolved = new();
    private readonly Dictionary<Type, bool> _isLayer = new();
    private readonly Dictionary<((Module, int), Type), Summary> _summaries = new();
    private readonly Dictionary<((Module, int), bool), bool[]> _armedAt = new();
    private readonly Dictionary<(Module, int), string?> _firstLayers = new();
    private readonly Dictionary<(Module, int), bool> _resumeWrappers = new();
    private readonly Dictionary<(Module, int), List<MethodBase>> _callers = new();
    private readonly HashSet<(Module, int)> _delegatesRunArmed = new();
    private readonly HashSet<((Module, int), int)> _armedDelegateLoads = new();
    private readonly Dictionary<Type, List<MethodBase>> _sites = new();
    private readonly Type[] _concrete;

    public SeedScopeAnalysis(Assembly assembly, Func<Type, bool>? include = null)
    {
        _module = assembly.ManifestModule;
        Types = LoadableTypes(assembly).Where(t => include is null || include(t)).ToArray();
        _concrete = Types.Where(t => t.IsClass && !IsGenerated(t)).ToArray();
        Builders = new HashSet<Type>(_concrete.Where(IsBuilder));
        IndexCalls();
        foreach (var builder in Builders) _sites[builder] = new List<MethodBase>();
        foreach (var method in Types.SelectMany(Methods))
        {
            foreach (var instruction in BodyOf(method).Code)
            {
                if (instruction.OpCode != OpCodes.Newobj || Resolve(method, instruction.Token) is not { DeclaringType: { } built })
                    continue;
                if (_sites.TryGetValue(Definition(built), out var sites)
                    && (Owner(method.DeclaringType!) != Definition(built) || method.IsStatic))
                    sites.Add(method);
            }
        }
    }

    public Type[] Types { get; }

    /// <summary>Concrete non-layer, non-network classes some constructor of which builds a layer before arming the scope.</summary>
    public HashSet<Type> Builders { get; }

    /// <summary>
    /// The first layer <paramref name="constructor"/> builds on a path that has not reset the scope,
    /// <see cref="IncompleteMessage"/> when the walk was cut off before it could tell, or null when every path resets
    /// before its first layer.
    /// </summary>
    public string? FirstLayerBeforeScopeReset(ConstructorInfo constructor)
    {
        // Kept, so the answer does not depend on what later walks have cached
        if (_firstLayers.TryGetValue(Key(constructor), out var cached)) return cached;
        var summary = SummaryOf(constructor, constructor.DeclaringType!, 0, new HashSet<(Module, int)>());
        var result = summary.Layer ?? (summary.Incomplete ? IncompleteMessage : null);
        _firstLayers[Key(constructor)] = result;
        return result;
    }

    /// <summary>
    /// Every place <paramref name="builder"/> is constructed that some call path reaches unarmed (or too deep to
    /// tell), named by the entry point that reaches it; "never constructed" when nothing in the assembly builds it.
    /// </summary>
    public IReadOnlyList<string> UnarmedConstructionSites(Type builder)
    {
        var problems = new List<string>();
        var definition = Definition(builder);
        var sites = _sites[definition];
        if (sites.Count == 0) problems.Add("never constructed in the assembly");
        var constructors = new HashSet<(Module, int)>(definition.GetConstructors(All).Select(Key));
        foreach (var site in sites)
        {
            string? problem = SiteProblem(site, Owner(site.DeclaringType!), constructors, 0, new HashSet<((Module, int), Type)>());
            if (problem is not null) problems.Add($"built in {Name(site)}, {problem}");
        }

        return problems.Distinct().ToList();
    }

    // Null when every call path into method's calls to calleeKeys runs armed, else the first that does not (or that
    // runs deeper than the walk goes). receiver is the type method runs on, which decides where a virtual call lands.
    private string? SiteProblem(MethodBase method, Type receiver, HashSet<(Module, int)> calleeKeys, int depth,
        HashSet<((Module, int), Type)> visited)
    {
        if (IsLayer(Owner(method.DeclaringType!))) return null; // a layer's children take the seeds the layer takes
        if (IsLayerFactory(method)) return null;

        // Armed inside this method on every path to every such call: whoever calls the method does not matter
        var code = BodyOf(method).Code;
        var methodKey = Key(method);
        var armed = ArmedAt(method, _delegatesRunArmed.Contains(methodKey));
        bool calls = false, allArmed = true;
        for (int i = 0; i < code.Length; i++)
        {
            if (!IsCallTo(method, code[i], calleeKeys)) continue;
            calls = true;
            allArmed &= armed[i] || _armedDelegateLoads.Contains((methodKey, i));
        }

        if (calls && allArmed) return null;

        // Otherwise a call runs in whatever scope the method was entered with, so every caller has to be armed. A
        // method already visited for this site either proved armed or is on the path being checked further up.
        if (!visited.Add((Key(method), receiver))) return null;
        if (depth > MaxDepth) return $"reached through {Name(method)} from {IncompleteMessage}";
        var (callers, keys) = CallersOf(method, receiver);
        // Only code outside the library calls a public constructor nothing here calls; a builder has to arm the scope
        // itself or be listed with the models that own it. Any other type, such as a network, is not checked for that.
        if (callers.Count == 0 && method is ConstructorInfo { IsPublic: true } && method.DeclaringType!.IsVisible
            && Builders.Contains(Definition(method.DeclaringType))) return null;
        if (callers.Count == 0) return $"reached from {Name(method)}, which no armed construction calls";
        foreach (var (caller, callerReceiver) in callers)
        {
            string? problem = SiteProblem(caller, callerReceiver, keys, depth + 1, visited);
            if (problem is not null) return problem;
        }

        return null;
    }

    private bool IsCallTo(MethodBase method, Instruction instruction, HashSet<(Module, int)> calleeKeys)
    {
        var op = instruction.OpCode;
        if (op != OpCodes.Call && op != OpCodes.Callvirt && op != OpCodes.Newobj && op != OpCodes.Ldftn && op != OpCodes.Ldvirtftn)
            return false;
        return Resolve(method, instruction.Token) is { } callee && calleeKeys.Contains(Key(callee));
    }

    // A public static method returning layers: every layer it builds goes to the caller, and the network the caller
    // hands them to re-seeds caller-built layers from its own seed (NeuralNetworkBase.SeedCallerBuiltLayers)
    private bool IsLayerFactory(MethodBase method) =>
        method is MethodInfo { IsStatic: true, IsPublic: true } info && info.DeclaringType is { IsPublic: true }
        && info.ReturnType.IsGenericType && info.ReturnType.GetGenericTypeDefinition() == typeof(IEnumerable<>)
        && info.ReturnType.GetGenericArguments()[0] is { } element
        && (element.IsGenericType && element.GetGenericTypeDefinition() == _layerInterface || IsLayer(element));

    // The methods that reach method running on receiver, each with the type it runs on, and the keys their calls to
    // method resolve to. A call through an overridden or interface method reaches this override only from receiver's
    // own chain (a call on this): the same call elsewhere lands on the override of whatever object it is made on.
    private (List<(MethodBase Caller, Type Receiver)> Callers, HashSet<(Module, int)> Keys) CallersOf(MethodBase method, Type receiver)
    {
        var exact = Key(method);
        var keys = new HashSet<(Module, int)> { exact };
        var declaring = method.DeclaringType!;
        bool iterator = IsGenerated(declaring) && method.Name == "MoveNext";
        if (iterator) keys.UnionWith(declaring.GetConstructors(All).Select(Key));
        var dispatchKeys = new HashSet<(Module, int)>();
        if (method is MethodInfo { IsVirtual: true } virtualMethod)
        {
            dispatchKeys.Add(Key(virtualMethod.GetBaseDefinition()));
            foreach (var contract in declaring.GetInterfaces())
            {
                InterfaceMapping map;
                try { map = declaring.GetInterfaceMap(contract); }
                catch (ArgumentException) { continue; }
                for (int i = 0; i < map.TargetMethods.Length; i++)
                    if (Key(map.TargetMethods[i]) == Key(virtualMethod)) dispatchKeys.Add(Key(map.InterfaceMethods[i]));
            }

            dispatchKeys.Remove(exact);
            keys.UnionWith(dispatchKeys);
        }

        // An iterator's GetEnumerator re-creates it; only the method that started it is a real caller
        var callers = new List<(MethodBase, Type)>();
        foreach (var key in keys)
        {
            if (!_callers.TryGetValue(key, out var list)) continue;
            bool dispatched = dispatchKeys.Contains(key);
            foreach (var caller in list.Distinct())
            {
                if (iterator && caller.DeclaringType == declaring) continue;
                var owner = Owner(caller.DeclaringType!);
                bool onThis = !caller.IsStatic && InChain(receiver, owner);
                if (dispatched && !onThis) continue;
                var entry = (caller, onThis ? receiver : owner);
                if (!callers.Contains(entry)) callers.Add(entry);
            }
        }

        return (callers, keys);
    }

    private void IndexCalls()
    {
        foreach (var method in Types.SelectMany(Methods))
        {
            var pendingDelegates = new List<(int Index, MethodBase Callee)>();
            var code = BodyOf(method).Code;
            var methodKey = Key(method);
            for (int i = 0; i < code.Length; i++)
            {
                var instruction = code[i];
                var opCode = instruction.OpCode;
                bool loadsFunction = opCode == OpCodes.Ldftn || opCode == OpCodes.Ldvirtftn;
                if (!loadsFunction && opCode != OpCodes.Call && opCode != OpCodes.Callvirt && opCode != OpCodes.Newobj) continue;
                var callee = Resolve(method, instruction.Token);
                if (callee?.DeclaringType is null || callee.Module != _module)
                {
                    // Any other method may invoke the delegates loaded before it (Action.Invoke does); only creating the
                    // delegate object leaves them pending for the wrapper they are handed to.
                    if (!loadsFunction && opCode != OpCodes.Newobj) pendingDelegates.Clear();
                    continue;
                }
                if (!_callers.TryGetValue(Key(callee), out var list)) _callers[Key(callee)] = list = new List<MethodBase>();
                list.Add(method);
                if (loadsFunction)
                {
                    pendingDelegates.Add((i, callee));
                }
                else if (opCode != OpCodes.Newobj && pendingDelegates.Count > 0)
                {
                    // A delegate handed to a method that invokes it only inside a resumed sequence runs armed.
                    // Record both the target key (for non-virtual methods/lambdas) and the exact load instruction
                    // (for virtual method groups like BuildFromConstructionSequence(InitializeLayers), where
                    // ldvirtftn resolves to the base definition rather than the concrete override).
                    if (IsResumeWrapper(callee))
                    {
                        foreach (var (index, d) in pendingDelegates)
                        {
                            _delegatesRunArmed.Add(Key(d));
                            _armedDelegateLoads.Add((methodKey, index));
                        }
                    }

                    pendingDelegates.Clear();
                }
            }
        }
    }

    // Resumes a sequence, and invokes its delegates only after the resume and before any restore, on every path
    private bool IsResumeWrapper(MethodBase method)
    {
        var key = Key(method);
        if (_resumeWrappers.TryGetValue(key, out bool wrapper)) return wrapper;
        wrapper = CallsScope(method, "ResumeSequence") && InvokesDelegatesOnlyArmed(method);
        _resumeWrappers[key] = wrapper;
        return wrapper;
    }

    // For each instruction, whether the scope is armed on every path that reaches it: reset or resumed in this method
    // and not restored since, armed by a base constructor that resets on every path, or entered armed
    private bool[] ArmedAt(MethodBase method, bool entryArmed)
    {
        var memo = (Key(method), entryArmed);
        if (_armedAt.TryGetValue(memo, out var cached)) return cached;
        var body = BodyOf(method);
        var seen = new int[body.Code.Length];
        var root = Owner(method.DeclaringType!);
        Walk(body, 0, entryArmed ? Armed : Unarmed, (i, state) =>
        {
            seen[i] |= 1 << state;
            var instruction = body.Code[i];
            var op = instruction.OpCode;
            if (op != OpCodes.Call && op != OpCodes.Callvirt) return state;
            var callee = Resolve(method, instruction.Token);
            if (callee?.DeclaringType is null) return state;
            if (callee.DeclaringType == _scope)
            {
                if (callee.Name is "ResetForModelConstruction" or "ResumeSequence") return Armed;
                return callee.Name == "RestoreScope" ? Unarmed : state;
            }

            // base(...) or this(...) into a NeuralNetworkBase constructor (which resets first thing), or into one that
            // resets on every path it returns from
            if (method.IsConstructor && callee.IsConstructor && op == OpCodes.Call && InChain(root, callee.DeclaringType)
                && (Derives(callee.DeclaringType, _networkBase)
                    || SummaryOf(callee, root, 1, new HashSet<(Module, int)>()) is { MustReset: true, Incomplete: false }))
                return Armed;
            return state;
        });

        var result = seen.Select(s => s == 1 << Armed).ToArray();
        _armedAt[memo] = result;
        return result;
    }

    // Whether the delegate loaded at index goes to a base(...) or this(...) constructor that invokes its delegates, and
    // only once the scope is armed. The next call or new object that is not a delegate takes it.
    private bool HandedToArmedBaseConstructor(MethodBase method, Instruction[] code, int index, Type root)
    {
        if (!method.IsConstructor) return false;
        for (int i = index + 1; i < code.Length; i++)
        {
            var op = code[i].OpCode;
            if (op == OpCodes.Callvirt) return false;
            if (op == OpCodes.Newobj)
            {
                if (Resolve(method, code[i].Token)?.DeclaringType is { } created && typeof(Delegate).IsAssignableFrom(created)) continue;
                return false;
            }

            if (op != OpCodes.Call) continue;
            return Resolve(method, code[i].Token) is { IsConstructor: true, DeclaringType: { } declaring } callee
                && callee.Module == _module && InChain(root, declaring) && InvokesDelegatesOnlyArmed(callee);
        }

        return false;
    }

    private bool InvokesDelegatesOnlyArmed(MethodBase method)
    {
        var armed = ArmedAt(method, entryArmed: false);
        var invocations = DelegateInvocations(method);
        return invocations.Count > 0 && invocations.All(i => armed[i])
            && DelegateHandovers(method).All(call => armed[call.Index] || !MayInvokeDelegate(call.Callee, new HashSet<(Module, int)>()));
    }

    // The calls that pass a delegate on, other than to a delegate or its constructor
    private IEnumerable<(int Index, MethodBase Callee)> DelegateHandovers(MethodBase method)
    {
        var code = BodyOf(method).Code;
        for (int i = 0; i < code.Length; i++)
        {
            var op = code[i].OpCode;
            if (op != OpCodes.Call && op != OpCodes.Callvirt && op != OpCodes.Newobj) continue;
            if (Resolve(method, code[i].Token) is not { DeclaringType: { } declaring } callee
                || typeof(Delegate).IsAssignableFrom(declaring)) continue;
            if (callee.GetParameters().Any(p => typeof(Delegate).IsAssignableFrom(p.ParameterType))) yield return (i, callee);
        }
    }

    // Whether a method that is given a delegate may invoke it: one outside this assembly may
    private bool MayInvokeDelegate(MethodBase method, HashSet<(Module, int)> seen)
    {
        if (method.Module != _module) return true;
        if (!seen.Add(Key(method))) return false;
        return method.IsAbstract || DelegateInvocations(method).Count > 0
            || DelegateHandovers(method).Any(call => MayInvokeDelegate(call.Callee, seen));
    }

    private List<int> DelegateInvocations(MethodBase method)
    {
        var code = BodyOf(method).Code;
        return Enumerable.Range(0, code.Length)
            .Where(i => (code[i].OpCode == OpCodes.Callvirt || code[i].OpCode == OpCodes.Call)
                        && Resolve(method, code[i].Token) is { Name: "Invoke", DeclaringType: { } d }
                        && typeof(Delegate).IsAssignableFrom(d))
            .ToList();
    }

    private bool IsBuilder(Type type) =>
        !type.IsAbstract && !IsLayer(type) && !Derives(type, _networkBase)
        && type.GetConstructors(All).Any(c => FirstLayerBeforeScopeReset(c) is not null);

    // What a call into a method does before the scope is reset: the first layer a path that has not reset builds,
    // whether every path that returns has reset, and whether the walk was cut short by depth or by recursion
    private sealed class Summary
    {
        public string? Layer;
        public bool MustReset;
        public bool Incomplete;
        public bool CutByRecursion;
    }

    private Summary SummaryOf(MethodBase method, Type root, int depth, HashSet<(Module, int)> onPath)
    {
        var memo = (Key(method), Definition(root));
        if (_summaries.TryGetValue(memo, out var cached)) return cached;
        // A call back into a method already on the path adds nothing new: checked before the depth limit
        if (onPath.Contains(Key(method))) return new Summary { CutByRecursion = true };
        if (depth > MaxDepth) return new Summary { Incomplete = true };
        onPath.Add(Key(method));
        try
        {
            var body = BodyOf(method);
            // A body whose every path throws never returns to its caller: vacuously reset
            var summary = new Summary { MustReset = body.Code.Length > 0 };
            Walk(body, 0, Unarmed, (i, state) =>
            {
                if (state == Armed) return Armed;
                var instruction = body.Code[i];
                var op = instruction.OpCode;
                if (op == OpCodes.Ret)
                {
                    summary.MustReset = false;
                    return StopPath;
                }

                if (op == OpCodes.Call || op == OpCodes.Newobj || op == OpCodes.Callvirt)
                {
                    var callee = Resolve(method, instruction.Token);
                    if (callee?.DeclaringType == _scope && callee.Name == "ResetForModelConstruction") return Armed;
                    if (op == OpCodes.Newobj && callee?.DeclaringType is { } built && IsLayer(built))
                    {
                        summary.Layer = Definition(built).Name;
                        return StopWalk;
                    }
                }

                // A delegate handed to a base constructor that invokes it only after resetting runs armed
                if (op == OpCodes.Ldftn && HandedToArmedBaseConstructor(method, body.Code, i, root)) return state;
                var followed = Followed(method, op, instruction.Token, root, includeFunctions: true);
                if (followed is null) return state;
                var nested = SummaryOf(followed, root, depth + 1, onPath);
                summary.Incomplete |= nested.Incomplete;
                summary.CutByRecursion |= nested.CutByRecursion;
                if (nested.Layer is not null)
                {
                    summary.Layer = nested.Layer;
                    return StopWalk;
                }

                return nested.MustReset && !nested.Incomplete ? Armed : state;
            });

            if (summary.Layer is not null || summary.Incomplete) summary.MustReset = false;
            // A result cut short by depth or recursion holds only where it was reached; complete ones are reused
            if (!summary.Incomplete && !summary.CutByRecursion) _summaries[memo] = summary;
            return summary;
        }
        finally
        {
            onPath.Remove(Key(method));
        }
    }

    // Visits every reachable (instruction, state) pair once. step returns the state after the instruction, StopPath to
    // end this path or StopWalk to end the whole walk. A leave runs the finally blocks it exits before its target; a
    // handler is entered with any state its try block holds. When region is a finally block, returns the states its
    // endfinally is reached with.
    private static HashSet<int> Walk(Body body, int start, int state, Func<int, int, int> step,
        ExceptionHandlingClause? region = null, WalkControl? control = null)
    {
        control ??= new WalkControl();
        var exits = new HashSet<int>();
        var seen = new HashSet<(int, int)>();
        var work = new Stack<(int Index, int State)>();
        work.Push((start, state));
        while (!control.Stopped)
        {
            // A handler entered from inside a finally being walked for a leave can lie outside it: the walk whose code
            // holds it goes on from there, so a handler that loops back to the same leave cannot re-enter that finally
            // forever
            for (int e = control.Escapes.Count - 1; e >= 0; e--)
            {
                var escaped = control.Escapes[e];
                if (region is not null && (escaped.Index < 0
                        || !Within(body.Code[escaped.Index].Offset, region.HandlerOffset, region.HandlerLength)))
                    continue;
                work.Push(escaped);
                control.Escapes.RemoveAt(e);
            }

            if (work.Count == 0) break;
            var (index, current) = work.Pop();
            if (index < 0 || index >= body.Code.Length || !seen.Add((index, current))) continue;
            var instruction = body.Code[index];
            foreach (var clause in body.Clauses)
            {
                if (!Within(instruction.Offset, clause.TryOffset, clause.TryLength)) continue;
                Enter(clause.HandlerOffset);
                if (clause.Flags == ExceptionHandlingClauseOptions.Filter) Enter(clause.FilterOffset);
            }

            void Enter(int offset)
            {
                var entry = (body.IndexAt(offset), current);
                if (region is null || Within(offset, region.HandlerOffset, region.HandlerLength)) work.Push(entry);
                else control.Escapes.Add(entry);
            }

            int next = step(index, current);
            if (next == StopWalk)
            {
                control.Stopped = true;
                break;
            }

            if (next == StopPath) continue;
            var op = instruction.OpCode;
            if (op == OpCodes.Ret || op == OpCodes.Throw || op == OpCodes.Rethrow || op == OpCodes.Endfilter || op == OpCodes.Jmp)
                continue;
            if (op == OpCodes.Endfinally)
            {
                if (region is not null && body.InnermostHandler(instruction.Offset) == region) exits.Add(next);
                continue;
            }

            if (op == OpCodes.Leave || op == OpCodes.Leave_S)
            {
                int target = instruction.Targets[0];
                var states = new HashSet<int> { next };
                foreach (var exited in body.Clauses
                             .Where(c => c.Flags == ExceptionHandlingClauseOptions.Finally
                                         && Within(instruction.Offset, c.TryOffset, c.TryLength)
                                         && !Within(target, c.TryOffset, c.TryLength))
                             .OrderBy(c => c.TryLength))
                {
                    var after = new HashSet<int>();
                    foreach (var s in states)
                        after.UnionWith(Walk(body, body.IndexAt(exited.HandlerOffset), s, step, exited, control));
                    states = after;
                }

                foreach (var s in states) work.Push((body.IndexAt(target), s));
                continue;
            }

            foreach (var target in instruction.Targets) work.Push((body.IndexAt(target), next));
            if (op.FlowControl != FlowControl.Branch) work.Push((index + 1, next));
        }

        return exits;
    }

    private sealed class WalkControl
    {
        public bool Stopped;

        public List<(int Index, int State)> Escapes { get; } = new();
    }

    private static bool Within(int offset, int start, int length) => offset >= start && offset < start + length;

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
        BodyOf(method).Code.Any(i => (i.OpCode == OpCodes.Call || i.OpCode == OpCodes.Callvirt)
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

    private readonly struct Instruction
    {
        public Instruction(int offset, OpCode opCode, int token, int[] targets)
        {
            Offset = offset;
            OpCode = opCode;
            Token = token;
            Targets = targets;
        }

        public int Offset { get; }
        public OpCode OpCode { get; }
        public int Token { get; }
        public int[] Targets { get; }
    }

    private sealed class Body
    {
        private readonly Dictionary<int, int> _indexByOffset = new();

        public Body(Instruction[] code, ExceptionHandlingClause[] clauses)
        {
            Code = code;
            Clauses = clauses;
            for (int i = 0; i < code.Length; i++) _indexByOffset[code[i].Offset] = i;
        }

        public Instruction[] Code { get; }

        public ExceptionHandlingClause[] Clauses { get; }

        public int IndexAt(int offset) => _indexByOffset.TryGetValue(offset, out int index) ? index : -1;

        public ExceptionHandlingClause? InnermostHandler(int offset) => Clauses
            .Where(c => Within(offset, c.HandlerOffset, c.HandlerLength))
            .OrderBy(c => c.HandlerLength)
            .FirstOrDefault();
    }

    private Body BodyOf(MethodBase method)
    {
        var key = Key(method);
        if (_bodies.TryGetValue(key, out var cached)) return cached;
        var list = new List<Instruction>();
        byte[]? il;
        ExceptionHandlingClause[] clauses;
        try
        {
            var body = method.GetMethodBody();
            il = body?.GetILAsByteArray();
            clauses = body?.ExceptionHandlingClauses.ToArray() ?? Array.Empty<ExceptionHandlingClause>();
        }
        catch (Exception e) when (e is InvalidOperationException or BadImageFormatException)
        {
            il = null;
            clauses = Array.Empty<ExceptionHandlingClause>();
        }

        int i = 0;
        while (il is not null && i < il.Length)
        {
            int offset = i;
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
            int end = i + size;
            int operand = i;
            int token = size == 4 && opCode.OperandType != OperandType.InlineSwitch ? BitConverter.ToInt32(il, i) : 0;
            int[] targets = opCode.OperandType switch
            {
                OperandType.ShortInlineBrTarget => new[] { end + (sbyte)il[operand] },
                OperandType.InlineBrTarget => new[] { end + BitConverter.ToInt32(il, operand) },
                OperandType.InlineSwitch => Enumerable.Range(0, BitConverter.ToInt32(il, operand))
                    .Select(n => end + BitConverter.ToInt32(il, operand + 4 + 4 * n)).ToArray(),
                _ => Array.Empty<int>()
            };
            i = end;
            list.Add(new Instruction(offset, opCode, token, targets));
        }

        var result = new Body(list.ToArray(), clauses);
        _bodies[key] = result;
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
