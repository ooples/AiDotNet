using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements a dropout layer for neural networks to prevent overfitting.
/// </summary>
/// <remarks>
/// <para>
/// Dropout is a regularization technique that randomly deactivates a fraction of neurons during
/// training, which helps prevent neural networks from overfitting. Overfitting occurs when a model
/// learns patterns that are specific to the training data but don't generalize well to new data.
/// </para>
/// <para><b>For Beginners:</b> Dropout is like randomly turning off some brain cells during training to make the network more robust.
/// 
/// Imagine a team that always practices together:
/// - They might develop specific patterns that only work with familiar teammates
/// - If some players are absent, the team struggles
/// 
/// Dropout forces the network to work even when some neurons are missing:
/// - During training, random neurons are turned off (set to zero)
/// - This prevents any single neuron from becoming too important
/// - The network learns multiple ways to solve the same problem
/// - It's like practicing with different team combinations each time
/// 
/// During actual use (inference), all neurons are active, but their outputs are slightly reduced
/// to compensate for having more active neurons than during training.
/// 
/// This technique significantly reduces overfitting, which is when a network gets too specialized
/// to its training data and performs poorly on new data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for computations (e.g., float, double).</typeparam>
[LayerCategory(LayerCategory.Regularization)]
[LayerTask(LayerTask.Regularization)]
[LayerProperty(IsTrainable = false, HasTrainingMode = true, TestInputShape = "1, 4")]
// Value-only: zeroes elements, never resizes. Rank-agnostic, so naming axes would invent meanings it
// does not have - OutputAxesFor is generated as the identity across every rank.
[ElementWiseShape(Note = "Randomly zeroes elements during training; shape is untouched at any rank.")]
[AutoParameters]
public partial class DropoutLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>
    /// The probability of dropping out (deactivating) a neuron during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the probability (between 0 and 1) that any given neuron will be dropped out 
    /// (set to zero) during the forward pass in training mode. A value of 0.5 means each neuron has a 
    /// 50% chance of being dropped.
    /// </para>
    /// <para><b>For Beginners:</b> This is how likely each neuron is to be turned off during training.
    /// 
    /// Think of it like rolling a dice for each neuron:
    /// - A dropout rate of 0.2 means a 20% chance of turning off each neuron
    /// - A dropout rate of 0.5 means a 50% chance (like flipping a coin)
    /// 
    /// Common values:
    /// - Small networks: 0.2 to 0.3 (turning off 20-30% of neurons)
    /// - Larger networks: 0.4 to 0.5 (turning off 40-50% of neurons)
    /// 
    /// Higher dropout rates provide stronger regularization but might make training more difficult.
    /// Lower dropout rates provide milder regularization.
    /// </para>
    /// </remarks>
    private readonly T _dropoutRate;
    private readonly double _dropoutRateDouble;

    /// <summary>
    /// The scaling factor applied to active neurons during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This scaling factor is applied to the neurons that remain active during training. The value is
    /// 1/(1-dropoutRate) and compensates for the reduced sum of activations caused by dropout.
    /// </para>
    /// <para><b>For Beginners:</b> This is how much to amplify the remaining active neurons.
    /// 
    /// When some neurons are turned off:
    /// - The total signal would be weaker (reduced by the dropout percentage)
    /// - To compensate, we make the remaining neurons stronger
    /// - If we drop 50% of neurons, we make the remaining ones 2 × stronger
    /// 
    /// The formula is simple: scale = 1 / (1 - dropout_rate)
    /// 
    /// Examples:
    /// - Dropout rate = 0.2 ? Scale = 1.25 (each remaining neuron is 25% stronger)
    /// - Dropout rate = 0.5 ? Scale = 2.0 (each remaining neuron is twice as strong)
    /// 
    /// This scaling ensures the expected sum of the activations remains the same during
    /// training and inference, which helps with stable learning.
    /// </para>
    /// </remarks>
    private readonly T _scale;
    private readonly double _scaleDouble;

    /// <summary>
    /// The binary mask that indicates which neurons were kept active during the last forward pass.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This tensor stores the dropout mask generated during the forward pass. Each element is either 0
    /// (for dropped neurons) or the scale value (for active neurons). This mask is used during
    /// backpropagation to ensure gradients only flow through the neurons that were active during the forward pass.
    /// </para>
    /// <para><b>For Beginners:</b> This is a record of which neurons were on or off during the last calculation.
    /// 
    /// Think of it like a map:
    /// - It has the same shape as the input data
    /// - Each position has either:
    ///   - 0 (if that neuron was turned off)
    ///   - The scale value (if that neuron was kept on)
    /// 
    /// During backpropagation (learning):
    /// - Only the neurons that were active during the forward pass receive updates
    /// - This ensures consistency between forward and backward passes
    /// 
    /// This mask is randomly generated each time, creating different patterns of active/inactive
    /// neurons for each training example.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.Scratch]
    [KeepsActivation("Refreshed in-place across forward calls for compiled-graph replay and mixed CPU/GPU dropout")]
    private Tensor<T>? _dropoutMask;

    /// <summary>
    /// The GPU-resident dropout mask from the last GPU forward pass.
    /// </summary>
    /// <remarks>
    /// This stores the GPU mask needed for GPU-resident backward pass. It is kept separate
    /// from _dropoutMask to support mixed CPU/GPU execution scenarios.
    /// </remarks>
    [ExternalState]
    private Tensor<T>? _gpuDropoutMask;

    /// <summary>
    /// Counter for generating unique random seeds per forward pass.
    /// </summary>
    private ulong _seedCounter;

    /// <summary>
    /// Cached delegate for <see cref="RefreshMaskTensorInPlace"/> to avoid a per-forward delegate allocation.
    /// </summary>
    private Action<Tensor<T>>? _refreshMaskDelegate;

    /// <inheritdoc />
    internal override long? StochasticDrawCounter
    {
        get => unchecked((long)System.Threading.Interlocked.Read(ref System.Runtime.CompilerServices.Unsafe.As<ulong, long>(ref _seedCounter)));
        set => System.Threading.Interlocked.Exchange(ref System.Runtime.CompilerServices.Unsafe.As<ulong, long>(ref _seedCounter), value ?? 0L);
    }

    /// <summary>
    /// Gets a value indicating whether this layer supports training mode.
    /// </summary>
    /// <value>
    /// Always <c>true</c> because dropout layers need to distinguish between training and inference modes.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property indicates that the dropout layer behaves differently during training and inference.
    /// During training, neurons are randomly dropped, while during inference all neurons remain active.
    /// </para>
    /// <para><b>For Beginners:</b> This tells the network that the layer behaves differently during training versus actual use.
    /// 
    /// A value of true means:
    /// - The layer needs to know whether it's in training mode or inference mode
    /// - It will apply dropout only during training
    /// - During actual use (inference), all neurons remain active
    /// 
    /// This is important because dropout is only applied during training to create robustness,
    /// but we want to use all available neurons when making actual predictions.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    /// <remarks>Dropout masks elements in place, so the output shape is the input shape.</remarks>
    protected override bool IsShapePreserving => true;

    /// <summary>
    /// Initializes a new instance of the <see cref="DropoutLayer{T}"/> class.
    /// </summary>
    /// <param name="dropoutRate">
    /// The probability of dropping out a neuron during training, between 0 and 1.
    /// A value of 0.5 means 50% of neurons will be randomly dropped during training.
    /// Default value is 0.5.
    /// </param>
    /// <exception cref="ArgumentException">
    /// Thrown when the dropout rate is not between 0 and 1.
    /// </exception>
    /// <remarks>
    /// <para>
    /// This constructor creates a new dropout layer with the specified dropout rate. The dropout layer does not
    /// change the shape of the input data; it only modifies the values by setting some of them to zero during
    /// training. The constructor also calculates the scaling factor used to maintain the expected magnitude of
    /// activations.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up the dropout layer with the specified dropout probability.
    /// 
    /// When creating a dropout layer, you only need to specify:
    /// - How likely each neuron is to be dropped (turned off) during training
    /// 
    /// For example:
    /// ```csharp
    /// // Create a layer that randomly turns off 30% of neurons during training
    /// var dropoutLayer = new DropoutLayer&lt;float>(0.3);
    /// 
    /// // Create a layer with the default 50% dropout rate
    /// var defaultDropout = new DropoutLayer&lt;float>();
    /// ```
    /// 
    /// The layer will automatically calculate the proper scaling factor to
    /// maintain the same average activation level before and after dropout.
    /// 
    /// The dropout rate must be between 0 and 1 (but not exactly 1), or the constructor
    /// will throw an exception.
    /// </para>
    /// </remarks>
    public DropoutLayer(
        [LayerState] double dropoutRate = 0.5)
        : base(Array.Empty<int>(), []) // Dropout layer doesn't change the shape of the input
    {
        if (dropoutRate < 0 || dropoutRate >= 1)
            throw new ArgumentException("Dropout rate must be between 0 and 1", nameof(dropoutRate));

        _dropoutRate = NumOps.FromDouble(dropoutRate);
        _dropoutRateDouble = dropoutRate;
        _scaleDouble = 1.0 / (1.0 - dropoutRate);
        _scale = NumOps.FromDouble(_scaleDouble);
    }

    /// <summary>
    /// Returns layer-specific metadata required for cloning/serialization.
    /// </summary>
    /// <remarks>
    /// The dropout rate is a constructor argument with no trainable-parameter backing,
    /// so it MUST be persisted here or it is lost on a serialize/deserialize-based clone.
    /// Without it, <see cref="Helpers.DeserializationHelper"/> reconstructs the layer via
    /// the <c>DropoutLayer(double dropoutRate = 0.5)</c> constructor and falls back to the
    /// 0.5 DEFAULT — silently turning a configured (e.g. 0.2) dropout model into a
    /// 0.5-dropout one whenever it is cloned through the eager DeepCopy path. The clone
    /// then trains with far more aggressive dropout than the original and diverges
    /// (issue #1679: EmotiVoice <c>MoreData_ShouldNotDegrade</c> — the cloned net2 trained
    /// with 0.5 dropout while net1 trained with the configured 0.2). The deserializer reads
    /// this key back at its DropoutLayer branch (<c>TryGetDouble(additionalParams, "DropoutRate")</c>).
    /// </remarks>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["DropoutRate"] = NumOps.ToDouble(_dropoutRate)
            .ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <summary>
    /// Performs the forward pass of the dropout layer.
    /// </summary>
    /// <param name="input">The input tensor from the previous layer.</param>
    /// <returns>
    /// During training: A tensor with randomly dropped neurons (set to zero) and the remaining
    /// neurons scaled up to maintain the expected output magnitude.
    /// During inference: The unchanged input tensor (no dropout is applied).
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method implements the forward pass of the dropout layer. During training mode, it randomly
    /// deactivates neurons according to the dropout rate and scales up the remaining neurons by the scaling
    /// factor. During inference mode, the input is passed through unchanged. The method maintains
    /// a dropout mask that records which neurons were kept active for use during backpropagation.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the layer processes input data by randomly turning off some neurons.
    /// 
    /// During training:
    /// 1. For each neuron in the input:
    ///    - Randomly decide if it should be active or dropped
    ///    - If dropped: Set its value to zero
    ///    - If kept: Scale its value up (multiply by the scale factor)
    /// 2. Remember which neurons were active in the dropout mask
    /// 
    /// During inference (when not training):
    /// - All neurons remain active
    /// - No scaling is applied
    /// - The input passes through unchanged
    /// 
    /// This random pattern of active/inactive neurons is different for each input,
    /// forcing the network to be resilient and not depend too much on any single neuron.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (!IsTrainingMode)
            return input;

        // Closes #1383: derive a deterministic seed from the layer's
        // RandomSeed + a forward-call counter so consecutive trainings in
        // the same process produce bit-identical dropout masks at the same
        // seed. Without this, TensorDropoutMask falls through to
        // RandomHelper.ThreadSafeRandom whose per-thread state advances
        // cumulatively across trainings — the canonical "two trainings at
        // the same seed give different weights" bug. When RandomSeed is
        // null (user opted out of reproducibility) we leave seed=null and
        // let the engine pick its default non-reproducible source.
        // Atomic increment via the shared AdvanceSeedCounter helper —
        // two concurrent Forward calls on the same layer instance
        // (multi-stream eval, parallel inference) never observe the
        // same counter value and defeat the determinism contract. The
        // helper centralizes the Interlocked.Increment + Unsafe.As
        // reinterpret so the GPU forward path below shares the exact
        // same atomic increment semantics.
        // A forward that is not a training step (resolving lazy shapes before a compiled trace, a closure objective's
        // warm-up) builds the same mask from the current counter without advancing it, so the next real step draws
        // the mask the eager tape would.
        // A closure objective's retrace of a step its probe already ran reuses the probe's counter (StepCounter).
        ulong counter = AiDotNet.Training.CompiledStepRandom<T>.InNonStepForward
            ? PeekSeedCounter()
            : AiDotNet.Training.CompiledStepRandom<T>.StepCounter(AdvanceSeedCounter);
        int? perCallSeed = StochasticDrawSeed(counter);

        // Fast CPU path: generate dropout mask via SplitMix64 integer threshold comparison
        // (avoids per-element INumericOperations<T> / NextDouble overhead in Engine.TensorDropoutMask)
        // and fuses the element-wise multiply when no gradient tape is recording.
        if (Engine.GetType() == typeof(CpuEngine)
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            var mask = TensorAllocator.Rent<T>(input._shape);
            _dropoutMask = mask;
            AiDotNet.Training.CompiledStepRandom<T>.RecordCustom(mask, _refreshMaskDelegate ??= RefreshMaskTensorInPlace, onDevice: true);

            if (!AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>() && input.IsContiguous)
            {
                var output = TensorAllocator.Rent<T>(input._shape);
                ApplyDropoutCpuFused(input, mask, output, _dropoutRateDouble, _scaleDouble, perCallSeed);
                return output;
            }

            FillDropoutMaskCpu(mask, _dropoutRateDouble, _scaleDouble, perCallSeed);
            return Engine.TensorMultiply(input, mask);
        }

        // === Vectorized: Use TensorDropoutMask for optimized dropout mask generation (Phase C: New IEngine methods) ===
        // TensorDropoutMask generates the mask with proper scaling in a single GPU/SIMD-accelerated call
        var engineMask = Engine.TensorDropoutMask<T>(input._shape, _dropoutRate, _scale, perCallSeed);
        _dropoutMask = engineMask;
        AiDotNet.Training.CompiledStepRandom<T>.RecordCustom(engineMask, _refreshMaskDelegate ??= RefreshMaskTensorInPlace, onDevice: true);

        // Apply mask using Engine for GPU/CPU accelerated element-wise multiplication
        return Engine.TensorMultiply(input, engineMask);
    }

    /// <summary>
    /// Refreshes the mask tensor captured by a fused compiled-training plan without
    /// replacing the tensor reference embedded in that plan.
    /// </summary>
    /// <remarks>
    /// A compiled plan traces <see cref="Forward"/> once and replays the resulting
    /// graph. Replacing <see cref="_dropoutMask"/> on a later call cannot affect that
    /// graph because it still owns the original tensor reference. Mutating the
    /// captured tensor in place gives each replay a fresh deterministic mask while
    /// preserving the compiled graph and its optimizer state.
    /// </remarks>
    internal void RefreshCompiledTrainingMask()
    {
        if (!IsTrainingMode || _dropoutMask is null || _dropoutMask.Length == 0)
            return;

        RefreshMaskTensorInPlace(_dropoutMask);
    }

    private void RefreshMaskTensorInPlace(Tensor<T> targetMask)
    {
        if (!IsTrainingMode || targetMask.Length == 0)
            return;

        // Through StepCounter, so a fused session that may still undo this replay keeps the counter it took: the eager
        // step of the same batch then reuses it instead of advancing the counter again.
        ulong counter = AiDotNet.Training.CompiledStepRandom<T>.StepCounter(AdvanceSeedCounter);
        int? perCallSeed = StochasticDrawSeed(counter);

        if (Engine.GetType() == typeof(CpuEngine)
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            FillDropoutMaskCpu(targetMask, _dropoutRateDouble, _scaleDouble, perCallSeed);
            return;
        }

        using var refreshedMask = Engine.TensorDropoutMask<T>(
            targetMask._shape, _dropoutRate, _scale, perCallSeed);
        if (refreshedMask.Length != targetMask.Length)
            throw new InvalidOperationException(
                $"Compiled dropout mask length changed from {targetMask.Length} to {refreshedMask.Length}.");

        // An engine copy: on a GPU engine the fresh mask stays on the device (a host span copy downloaded it, then an
        // invalidation uploaded it again), and the copy itself makes the destination's device value current, so the
        // callers bump no version (a bump would mark that copy stale and re-upload the old host values).
        Engine.TensorCopy(refreshedMask, targetMask);
    }

    private static ulong InitDropoutState(int? seed)
    {
        ulong s;
        if (seed.HasValue)
        {
            s = unchecked((ulong)(uint)seed.Value);
        }
        else
        {
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.ThreadSafeRandom;
            s = unchecked(((ulong)(uint)rng.Next() << 32) | (uint)rng.Next());
        }
        // Finalize via SplitMix64 mixer so seeds differing in low bits produce independent streams.
        s += 0x9E3779B97F4A7C15UL;
        s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9UL;
        s = (s ^ (s >> 27)) * 0x94D049BB133111EBUL;
        return s ^ (s >> 31);
    }

    private static void FillDropoutMaskCpu(Tensor<T> mask, double dropoutRate, double scale, int? seed)
    {
        ulong state = InitDropoutState(seed);
        ulong threshold = dropoutRate <= 0.0 ? 0UL : (ulong)(dropoutRate * (double)ulong.MaxValue);
        int len = mask.Length;

        if (typeof(T) == typeof(float))
        {
            var mSpan = ((Tensor<float>)(object)mask).AsWritableSpan();
            float scaleF = (float)scale;
            for (int i = 0; i < len; i++)
            {
                state += 0x9E3779B97F4A7C15UL;
                ulong z = state;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z ^= z >> 31;
                mSpan[i] = z >= threshold ? scaleF : 0f;
            }
        }
        else
        {
            var mSpan = ((Tensor<double>)(object)mask).AsWritableSpan();
            for (int i = 0; i < len; i++)
            {
                state += 0x9E3779B97F4A7C15UL;
                ulong z = state;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z ^= z >> 31;
                mSpan[i] = z >= threshold ? scale : 0.0;
            }
        }
    }

    private static void ApplyDropoutCpuFused(Tensor<T> input, Tensor<T> mask, Tensor<T> output, double dropoutRate, double scale, int? seed)
    {
        ulong state = InitDropoutState(seed);
        ulong threshold = dropoutRate <= 0.0 ? 0UL : (ulong)(dropoutRate * (double)ulong.MaxValue);
        int len = input.Length;

        if (typeof(T) == typeof(float))
        {
            var inSpan = ((Tensor<float>)(object)input).AsSpan();
            var mSpan = ((Tensor<float>)(object)mask).AsWritableSpan();
            var outSpan = ((Tensor<float>)(object)output).AsWritableSpan();
            float scaleF = (float)scale;
            for (int i = 0; i < len; i++)
            {
                state += 0x9E3779B97F4A7C15UL;
                ulong z = state;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z ^= z >> 31;
                if (z >= threshold)
                {
                    mSpan[i] = scaleF;
                    outSpan[i] = inSpan[i] * scaleF;
                }
                else
                {
                    mSpan[i] = 0f;
                    outSpan[i] = 0f;
                }
            }
        }
        else
        {
            var inSpan = ((Tensor<double>)(object)input).AsSpan();
            var mSpan = ((Tensor<double>)(object)mask).AsWritableSpan();
            var outSpan = ((Tensor<double>)(object)output).AsWritableSpan();
            for (int i = 0; i < len; i++)
            {
                state += 0x9E3779B97F4A7C15UL;
                ulong z = state;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z ^= z >> 31;
                if (z >= threshold)
                {
                    mSpan[i] = scale;
                    outSpan[i] = inSpan[i] * scale;
                }
                else
                {
                    mSpan[i] = 0.0;
                    outSpan[i] = 0.0;
                }
            }
        }
    }

    /// <summary>
    /// Its forward caches serve only the next backward and are rewritten by every forward. Only this exact type has been
    /// checked: a derived layer may keep more, so it counts as keeping a result.
    /// </summary>
    protected internal override bool KeepsResultsBetweenCalls => GetType() != typeof(DropoutLayer<T>);

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method resets the internal state of the layer by clearing the cached input and dropout masks
    /// (both CPU and GPU) from previous forward and backward passes. This is useful when starting to
    /// process a new batch of data or when switching between training and inference modes.
    /// </para>
    /// </remarks>
    public override void ResetState()
    {
        // Clear cached CPU values
        _dropoutMask = null;

        // Clean up GPU resources
        _gpuDropoutMask?.Dispose();
        _gpuDropoutMask = null;

        // Reset the dropout-mask seed counter. Closes #1383: ResetState
        // is the canonical "fresh training session" boundary; without
        // this, a second training on the same layer instance would
        // resume the counter where the previous left off, producing
        // different masks than a fresh layer instance at the same
        // RandomSeed would.
        //
        // Use Interlocked.Exchange (via Unsafe.As reinterpret to long)
        // so this write has the same memory-ordering semantics as the
        // Interlocked.Increment in AdvanceSeedCounter — mixing plain
        // assignment with Interlocked operations on the same field can
        // produce torn or stale reads on 32-bit runtimes.
        System.Threading.Interlocked.Exchange(
            ref System.Runtime.CompilerServices.Unsafe.As<ulong, long>(ref _seedCounter), 0L);
    }

    /// <summary>
    /// Advances the internal forward-call counter atomically and returns
    /// the PRE-increment value (i.e., the same semantics as a post-fix
    /// <c>_seedCounter++</c>). Used by both the CPU and GPU Forward paths
    /// to read+increment the counter under a single
    /// <see cref="System.Threading.Interlocked"/>-ordered operation so
    /// the field's memory model is consistent with the
    /// <see cref="System.Threading.Interlocked.Exchange(ref long, long)"/>
    /// reset in <see cref="ResetState"/>.
    /// </summary>
    /// <summary>The counter value the next <see cref="AdvanceSeedCounter"/> returns, without advancing it.</summary>
    private ulong PeekSeedCounter()
        => unchecked((ulong)System.Threading.Interlocked.Read(
            ref System.Runtime.CompilerServices.Unsafe.As<ulong, long>(ref _seedCounter)));

    private ulong AdvanceSeedCounter()
    {
        long incremented = System.Threading.Interlocked.Increment(
            ref System.Runtime.CompilerServices.Unsafe.As<ulong, long>(ref _seedCounter));
        // Interlocked.Increment returns the POST-increment value; subtract
        // 1 to recover the pre-increment value the callers expect.
        return unchecked((ulong)(incremented - 1));
    }

    #region ONNX Export

    /// <summary>
    /// Dropout in inference mode is a no-op. We emit an ONNX <c>Identity</c>
    /// op so the graph structure is preserved (downstream tools still see the
    /// dropout layer's presence) without changing the numeric output.
    /// </summary>
    public override AiDotNet.Onnx.OnnxLayerOutputs ConvertToOnnx(
        AiDotNet.Onnx.OnnxGraphBuilder builder,
        AiDotNet.Onnx.OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));

        var outputName = builder.NextTensorName("dropout_identity");
        builder.AddOp("Identity",
            inputs: new[] { inputs.Primary },
            outputs: new[] { outputName });
        builder.PropagateTensorShape(inputs.Primary, outputName);
        return new AiDotNet.Onnx.OnnxLayerOutputs(outputName);
    }

    #endregion
}
