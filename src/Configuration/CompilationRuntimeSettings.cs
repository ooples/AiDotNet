using System;
using System.Reflection;
using System.Threading;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;

namespace AiDotNet.Configuration;

/// <summary>
/// Thread-safe process and thread-local bridge that applies <see cref="CompilationOptions"/> across
/// <c>TensorCodecOptions</c>, <c>DirectGpuTensorEngine</c>, <c>LayerBase&lt;T&gt;</c> derived-weight caches,
/// <c>GradientBasedOptimizerBase</c> GPU scalar buffers, <c>CompiledTapeTrainingStep</c>, and dynamic MoE routing.
/// </summary>
internal static class CompilationRuntimeSettings
{
    private static CompilationOptions s_default = CompilationOptions.Default;

    [ThreadStatic]
    private static CompilationOptions? t_current;

    [ThreadStatic]
    private static CompilationOptions? t_lastAppliedSource;

    [ThreadStatic]
    private static JitCompilationConfig? t_lastAppliedJit;

    [ThreadStatic]
    private static long t_lastAppliedFingerprint;

    [ThreadStatic]
    private static TensorCodecOptions? t_lastAppliedCodec;

    internal static CompilationOptions Current => t_current ?? Volatile.Read(ref s_default);

    internal static bool IsCompilationEnabled => Current.Mode != ExecutionMode.Eager;

    internal static bool ThrowOnCompilationFailure => Current.Mode == ExecutionMode.StrictCompiled;

    internal static bool CudaGraphTreesEnabled
        => IsCompilationEnabled && Current.EnableCudaGraphTrees && AiDotNetEngine.Current.Unwrap() is DirectGpuTensorEngine;

    internal static bool MultiBucketShapeRoutingEnabled
        => IsCompilationEnabled && Current.EnableMultiBucketShapeRouting;

    internal static bool SegmentedBlockGraphsEnabled
        => IsCompilationEnabled && Current.EnableSegmentedBlockGraphs;

    internal static bool GpuResidentOptimizerScalarsEnabled
        => Current.EnableGpuResidentOptimizerScalars;

    internal static bool DevicePredicatedDynamicRoutingEnabled
        => Current.EnableDevicePredicatedDynamicRouting;

    internal static bool PreferDirectPtx
        => !Current.AllowExternalVendorLibraries || Current.PreferSelfContainedDirectPtx;

    /// <summary>
    /// Applies <paramref name="options"/> (plus any explicit overrides from <paramref name="jitConfig"/> when the
    /// caller also invoked <c>ConfigureJitCompilation</c>) to the active thread and engine runtime.
    /// </summary>
    /// <param name="options">The options to apply; <c>null</c> applies <see cref="CompilationOptions.Default"/>.</param>
    /// <param name="jitConfig">Explicit JIT overrides, or <c>null</c>.</param>
    /// <param name="setAsProcessDefault">Also make <paramref name="options"/> the default of threads that never applied any.</param>
    /// <param name="configureBackendRuntime">Also push the process-wide Tensors backend policy (TF32, vendor libraries,
    /// autotune, inference CUDA graphs). A thread-scoped apply (<see cref="Push"/>) leaves it alone: it is not per thread.</param>
    internal static void Apply(
        CompilationOptions? options,
        JitCompilationConfig? jitConfig = null,
        bool setAsProcessDefault = false,
        bool configureBackendRuntime = true)
    {
        var sourceOptions = options ?? CompilationOptions.Default;
        long fp = ComputeFastFingerprint(sourceOptions, jitConfig);
        if (!setAsProcessDefault
            && t_current is not null
            && t_lastAppliedCodec is not null
            && ReferenceEquals(t_lastAppliedSource, sourceOptions)
            && ReferenceEquals(t_lastAppliedJit, jitConfig)
            && t_lastAppliedFingerprint == fp)
        {
            DerivedTensorCacheSettings.SetThreadOverride(t_current.EnableDerivedWeightCaching);
            if (!ReferenceEquals(TensorCodecOptions.Current, t_lastAppliedCodec))
            {
                TensorCodecOptions.SetCurrent(t_lastAppliedCodec);
            }
            return;
        }

        var resolved = options is not null ? new CompilationOptions(options) : CompilationOptions.Default;
        resolved.Validate();

        if (setAsProcessDefault)
        {
            Volatile.Write(ref s_default, resolved);
            DerivedTensorCacheSettings.DefaultEnabled = resolved.EnableDerivedWeightCaching;
        }

        t_current = resolved;
        DerivedTensorCacheSettings.SetThreadOverride(resolved.EnableDerivedWeightCaching);

        bool compileEnabled = resolved.Mode != ExecutionMode.Eager && (jitConfig?.Enabled ?? true);
        bool fusionEnabled = compileEnabled && resolved.EnableHybridFusionTileIr;
        bool mixedPrecision = resolved.PrecisionTier is ComputePrecisionTier.BF16 or ComputePrecisionTier.FP16
            || (jitConfig?.EnableMixedPrecisionCompilation ?? false);

        if (jitConfig is not null)
        {
            jitConfig.Validate();
        }

        var codecOptions = new TensorCodecOptions
        {
            EnableCompilation = compileEnabled,
            EnableDataflowFusion = fusionEnabled && (jitConfig?.EnableDataflowFusion ?? true),
            EnableAlgebraicBackward = fusionEnabled && (jitConfig?.EnableAlgebraicBackward ?? true),
            EnableSpectralDecomposition = jitConfig?.EnableSpectralDecomposition ?? false,
            SpectralErrorTolerance = jitConfig?.SpectralErrorTolerance ?? 1e-5f,
            DataflowFusionMaxHidden = jitConfig?.DataflowFusionMaxHidden ?? 512,
            EnableConvBnFusion = fusionEnabled && (jitConfig?.EnableConvBnFusion ?? true),
            EnableAttentionFusion = fusionEnabled && (jitConfig?.EnableAttentionFusion ?? true),
            EnablePointwiseFusion = fusionEnabled && (jitConfig?.EnablePointwiseFusion ?? true),
            EnableConstantFolding = compileEnabled && (jitConfig?.EnableConstantFolding ?? true),
            EnableForwardCSE = compileEnabled && (jitConfig?.EnableForwardCSE ?? true),
            EnableBlasBatch = compileEnabled && (jitConfig?.EnableBlasBatch ?? true),
            EnableMixedPrecision = mixedPrecision,
            UseCublas = resolved.AllowExternalVendorLibraries,
            UseCudnn = resolved.AllowExternalVendorLibraries,
            UseCudnnBatchNorm = resolved.AllowExternalVendorLibraries,
        };
        TensorCodecOptions.SetCurrent(codecOptions);

        if (configureBackendRuntime)
        {
            TryConfigureTensorBackendRuntime(resolved, compileEnabled);
        }

        t_lastAppliedSource = sourceOptions;
        t_lastAppliedJit = jitConfig;
        t_lastAppliedFingerprint = fp;
        t_lastAppliedCodec = codecOptions;
    }

    /// <summary>
    /// Applies <paramref name="options"/> to the calling thread until the returned scope is disposed, which puts back
    /// everything the thread had: its compilation options, its <see cref="TensorCodecOptions"/> (including "none") and
    /// BLAS determinism override, and its derived-weight caching override. Dispose it on the same thread, with no await
    /// in between. The process default is not touched, nor the process-wide backend policy unless
    /// <paramref name="configureBackendRuntime"/> asks for it (it is not per thread, so it is not put back).
    /// </summary>
    internal static ThreadScope Push(
        CompilationOptions? options, JitCompilationConfig? jitConfig, bool configureBackendRuntime = false)
    {
        var scope = SaveThread();
        Apply(options, jitConfig, setAsProcessDefault: false, configureBackendRuntime: configureBackendRuntime);
        return scope;
    }

    /// <summary>Captures the calling thread's compilation state, unchanged, for <see cref="ThreadScope.Dispose"/> to put back.</summary>
    internal static ThreadScope SaveThread() => new(
        t_current, t_lastAppliedSource, t_lastAppliedJit, t_lastAppliedFingerprint, t_lastAppliedCodec,
        TensorCodecOptions.Save(), DerivedTensorCacheSettings.ThreadOverride);

    /// <summary>
    /// The calling thread's compilation state captured by <see cref="Push"/> or <see cref="SaveThread"/>; disposing it
    /// (once - later calls do nothing) restores that state on the disposing thread.
    /// </summary>
    internal sealed class ThreadScope : IDisposable
    {
        private readonly CompilationOptions? _current;
        private readonly CompilationOptions? _lastSource;
        private readonly JitCompilationConfig? _lastJit;
        private readonly long _lastFingerprint;
        private readonly TensorCodecOptions? _lastCodec;
        private readonly TensorCodecOptions.Scope _codec;
        private readonly bool? _derivedCacheOverride;
        private bool _disposed;

        internal ThreadScope(
            CompilationOptions? current, CompilationOptions? lastSource, JitCompilationConfig? lastJit, long lastFingerprint,
            TensorCodecOptions? lastCodec, TensorCodecOptions.Scope codec, bool? derivedCacheOverride)
        {
            _current = current;
            _lastSource = lastSource;
            _lastJit = lastJit;
            _lastFingerprint = lastFingerprint;
            _lastCodec = lastCodec;
            _codec = codec;
            _derivedCacheOverride = derivedCacheOverride;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            t_current = _current;
            t_lastAppliedSource = _lastSource;
            t_lastAppliedJit = _lastJit;
            t_lastAppliedFingerprint = _lastFingerprint;
            t_lastAppliedCodec = _lastCodec;
            _codec.Dispose();
            DerivedTensorCacheSettings.SetThreadOverride(_derivedCacheOverride);
        }
    }

    /// <summary>
    /// Converts <paramref name="options"/> into a compatible <see cref="JitCompilationConfig"/> view so legacy callers
    /// inspecting <c>JitCompilationConfig</c> observe consistent flags.
    /// </summary>
    internal static JitCompilationConfig ToJitCompilationConfig(CompilationOptions options, JitCompilationConfig? baseJit = null)
    {
        options.Validate();
        if (options.Mode == ExecutionMode.Eager)
        {
            return new JitCompilationConfig
            {
                Enabled = false,
                PersistCompiledProgram = options.PersistCompiledProgram,
                ThrowOnFailure = false,
            };
        }

        var source = baseJit ?? JitCompilationConfig.Default;
        return new JitCompilationConfig
        {
            Enabled = source.Enabled,
            PersistCompiledProgram = options.PersistCompiledProgram && source.PersistCompiledProgram,
            ThrowOnFailure = options.Mode == ExecutionMode.StrictCompiled || source.ThrowOnFailure,
            EnableDataflowFusion = options.EnableHybridFusionTileIr && source.EnableDataflowFusion,
            EnableAlgebraicBackward = options.EnableHybridFusionTileIr && source.EnableAlgebraicBackward,
            EnableSpectralDecomposition = source.EnableSpectralDecomposition,
            SpectralErrorTolerance = source.SpectralErrorTolerance,
            DataflowFusionMaxHidden = source.DataflowFusionMaxHidden,
            EnableConvBnFusion = options.EnableHybridFusionTileIr && source.EnableConvBnFusion,
            EnableAttentionFusion = options.EnableHybridFusionTileIr && source.EnableAttentionFusion,
            EnablePointwiseFusion = options.EnableHybridFusionTileIr && source.EnablePointwiseFusion,
            EnableConstantFolding = source.EnableConstantFolding,
            EnableForwardCSE = source.EnableForwardCSE,
            EnableBlasBatch = source.EnableBlasBatch,
            EnableMixedPrecisionCompilation =
                options.PrecisionTier is ComputePrecisionTier.BF16 or ComputePrecisionTier.FP16
                || source.EnableMixedPrecisionCompilation,
        };
    }

    private static long ComputeFastFingerprint(CompilationOptions o, JitCompilationConfig? j)
    {
        unchecked
        {
            long h = 1469598103934665603L;
            h = (h ^ (int)o.Mode) * 1099511628211L;
            h = (h ^ (int)o.PrecisionTier) * 1099511628211L;
            int boolBits =
                (o.EnableDerivedWeightCaching ? 1 : 0)
                | (o.EnableCudaGraphTrees ? 2 : 0)
                | (o.EnableMultiBucketShapeRouting ? 4 : 0)
                | (o.EnableSegmentedBlockGraphs ? 8 : 0)
                | (o.EnableHybridFusionTileIr ? 16 : 0)
                | (o.EnableMaxAutotune ? 32 : 0)
                | (o.AllowExternalVendorLibraries ? 64 : 0)
                | (o.PreferSelfContainedDirectPtx ? 128 : 0)
                | (o.EnableGpuResidentOptimizerScalars ? 256 : 0)
                | (o.EnableDevicePredicatedDynamicRouting ? 512 : 0)
                | (o.PersistCompiledProgram ? 1024 : 0);
            h = (h ^ boolBits) * 1099511628211L;
            h = (h ^ (o.SequenceLengthBuckets?.Length ?? -1)) * 1099511628211L;
            h = (h ^ (o.BatchSizeBuckets?.Length ?? -1)) * 1099511628211L;
            if (j is not null)
            {
                int jitBits =
                    (j.Enabled ? 1 : 0)
                    | (j.EnableDataflowFusion ? 2 : 0)
                    | (j.EnableAlgebraicBackward ? 4 : 0)
                    | (j.EnableConvBnFusion ? 8 : 0)
                    | (j.EnableAttentionFusion ? 16 : 0)
                    | (j.EnablePointwiseFusion ? 32 : 0)
                    | (j.EnableConstantFolding ? 64 : 0)
                    | (j.EnableForwardCSE ? 128 : 0)
                    | (j.EnableBlasBatch ? 256 : 0)
                    | (j.EnableMixedPrecisionCompilation ? 512 : 0);
                h = (h ^ jitBits) * 1099511628211L;
            }
            return h;
        }
    }

    private static class BackendReflectionCache
    {
        internal static readonly Action<bool>? SetAllowTf32;
        internal static readonly Action<bool>? SetConvTf32;
        internal static readonly Action<bool>? SetAllowVendor;
        internal static readonly Action<bool>? SetPreferDirectPtx;
        internal static readonly Action<bool>? SetEnableTf32;
        internal static readonly Action<bool>? SetEnableMaxAutotune;
        internal static readonly Action<string?>? SetAutotuneCacheDir;
        internal static readonly FieldInfo? FloatInferGraphField;
        internal static readonly FieldInfo? DoubleInferGraphField;
        internal static readonly Action<bool>? SetFloatWeightNormWorkspace;

        static BackendReflectionCache()
        {
            try
            {
                var tensorsAssembly = typeof(TensorCodecOptions).Assembly;
                var policyType = tensorsAssembly.GetType("AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaDispatchPolicy");
                if (policyType is not null)
                {
                    SetAllowTf32 = BuildBoolSetter(policyType, "AllowTF32");
                    SetConvTf32 = BuildBoolSetter(policyType, "ConvReducedPrecisionTF32");
                    SetAllowVendor = BuildBoolSetter(policyType, "AllowVendorLibraries");
                    SetPreferDirectPtx = BuildBoolSetter(policyType, "PreferDirectPtx");
                    SetEnableTf32 = BuildBoolSetter(policyType, "EnableTf32");
                    SetEnableMaxAutotune = BuildBoolSetter(policyType, "EnableMaxAutotune");

                    var cacheProp = policyType.GetProperty("AutotuneCacheDirectory");
                    var cacheSetter = cacheProp?.GetSetMethod();
                    if (cacheSetter is not null && cacheProp is not null && cacheProp.PropertyType == typeof(string))
                    {
                        SetAutotuneCacheDir = (Action<string?>)Delegate.CreateDelegate(typeof(Action<string?>), cacheSetter);
                    }
                }

                const BindingFlags flags = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
                var openPlanType = tensorsAssembly.GetType("AiDotNet.Tensors.Engines.Compilation.CompiledInferencePlan`1");
                if (openPlanType is not null)
                {
                    var floatField = openPlanType.MakeGenericType(typeof(float)).GetField("InferenceCudaGraphOverride", flags);
                    if (floatField is not null && floatField.FieldType == typeof(bool?))
                        FloatInferGraphField = floatField;

                    var doubleField = openPlanType.MakeGenericType(typeof(double)).GetField("InferenceCudaGraphOverride", flags);
                    if (doubleField is not null && doubleField.FieldType == typeof(bool?))
                        DoubleInferGraphField = doubleField;
                }

                var openTrainPlanType = tensorsAssembly.GetType("AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan`1");
                if (openTrainPlanType is not null)
                {
                    var wnProp = openTrainPlanType.MakeGenericType(typeof(float)).GetProperty("GpuWeightNormWorkspaceEnabled", flags);
                    var wnSetter = wnProp?.GetSetMethod(nonPublic: true);
                    if (wnSetter is not null && wnProp is not null && wnProp.PropertyType == typeof(bool))
                    {
                        SetFloatWeightNormWorkspace = (Action<bool>)Delegate.CreateDelegate(typeof(Action<bool>), wnSetter);
                    }
                }
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "CompilationRuntimeSettings: initializing the Tensors backend runtime policy handles failed; " +
                    $"package defaults stay in effect. {ex.GetType().Name}: {ex.Message}");
            }
        }

        private static Action<bool>? BuildBoolSetter(Type targetType, string propertyName)
        {
            var prop = targetType.GetProperty(propertyName);
            var setter = prop?.GetSetMethod();
            if (setter is not null && prop is not null && prop.PropertyType == typeof(bool))
            {
                return (Action<bool>)Delegate.CreateDelegate(typeof(Action<bool>), setter);
            }
            return null;
        }
    }

    private static void TryConfigureTensorBackendRuntime(CompilationOptions options, bool compileEnabled)
    {
        try
        {
            bool allowTf32 = options.PrecisionTier == ComputePrecisionTier.TF32;
            BackendReflectionCache.SetAllowTf32?.Invoke(allowTf32);
            BackendReflectionCache.SetConvTf32?.Invoke(allowTf32);
            BackendReflectionCache.SetAllowVendor?.Invoke(options.AllowExternalVendorLibraries);
            BackendReflectionCache.SetPreferDirectPtx?.Invoke(!options.AllowExternalVendorLibraries || options.PreferSelfContainedDirectPtx);
            BackendReflectionCache.SetEnableTf32?.Invoke(allowTf32);
            BackendReflectionCache.SetEnableMaxAutotune?.Invoke(options.EnableMaxAutotune);
            if (options.EnableMaxAutotune)
            {
                BackendReflectionCache.SetAutotuneCacheDir?.Invoke(options.ResolveEffectiveAutotuneCacheDirectory());
            }

            bool enableInferCudaGraph = compileEnabled && options.EnableCudaGraphTrees;
            object boxedFlag = (bool?)enableInferCudaGraph;
            BackendReflectionCache.FloatInferGraphField?.SetValue(null, boxedFlag);
            BackendReflectionCache.DoubleInferGraphField?.SetValue(null, boxedFlag);
            BackendReflectionCache.SetFloatWeightNormWorkspace?.Invoke(enableInferCudaGraph);
        }
        catch (Exception ex)
        {
            // Optional cross-assembly runtime hints never fail model construction on older Tensors packages, but a
            // throwing setter can leave the backend policy partially updated, so record it rather than discard it.
            System.Diagnostics.Trace.TraceWarning(
                "CompilationRuntimeSettings: applying the Tensors backend runtime policy failed; remaining policy " +
                $"updates were skipped and the package defaults stay in effect for them. {ex.GetType().Name}: {ex.Message}");
        }
    }
}
