using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Shared base for the computer-vision detection and OCR families: object detection
/// (<see cref="ObjectDetectionTestBase{T}"/>), text detection
/// (<see cref="TextDetectionTestBase{T}"/>) and text recognition (<see cref="OCRTestBase{T}"/>).
/// </summary>
/// <remarks>
/// <para>
/// These models are <c>IFullModel&lt;T, Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt;</c> built on
/// <c>ModelBase</c>, NOT <c>INeuralNetworkModel</c>: they hold their layers as discrete private
/// fields rather than an enumerable layer collection, and expose no architecture object. So they
/// cannot use <c>NeuralNetworkModelTestBase</c>, whose invariants are written against
/// <c>Layers</c>, <c>GetArchitecture()</c> and <c>GetNamedLayerActivations()</c>. This base
/// carries the part of the contract they DO share - the <c>IFullModel</c> surface - and each
/// domain base adds the invariants specific to its output format.
/// </para>
/// <para>
/// Two of the invariants here exist because the shared contract was silently broken:
/// <see cref="Train_ShouldChangeParameters"/> pins that training does something at all, and
/// <see cref="Clone_ShouldNotShareParameterStorage"/> pins that a clone owns its own weights.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type the model is expressed in.</typeparam>
public abstract class DetectionModelTestBase<T>
    where T : struct
{
    /// <summary>Numeric operations for <typeparamref name="T"/>.</summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Converts a double to <typeparamref name="T"/>.</summary>
    protected static T ToT(double value) => NumOps.FromDouble(value);

    /// <summary>Converts a <typeparamref name="T"/> to double.</summary>
    protected static double ToD(T value) => NumOps.ToDouble(value);

    /// <summary>
    /// Builds the model under test. The generated fixtures override this.
    /// </summary>
    protected abstract IFullModel<T, Tensor<T>, Tensor<T>> CreateModel();

    /// <summary>
    /// Shape of the image tensor fed to the model, as NCHW. Detection and OCR backbones are
    /// convolutional and downsample by up to 32x, so the spatial dimensions must stay a multiple
    /// of 32 for the feature-pyramid levels to line up.
    /// </summary>
    protected virtual int[] InputShape => [1, 3, 64, 64];

    /// <summary>
    /// Number of training steps the training invariants take. Detection losses are slow per step,
    /// so this stays small; the invariants assert that something changed, not that the model
    /// converged.
    /// </summary>
    protected virtual int TrainingIterations => 2;

    /// <summary>
    /// Shape of the image the loss-reduction contract trains on. Defaults to <see cref="InputShape"/>.
    /// A model overrides it only when the default is below the smallest resolution its training is
    /// well conditioned at. The YoloConv detectors (YOLOv8/9/10/11) on 64x64 leave P5 at 2x2, where each
    /// BatchNorm normalizes four values: YOLOv9-t's stacked RepNCSPELAN4 stages drive the gradient norm
    /// to ~1000 there (~22 at 128x128), and YOLOv8n stops descending once BatchNorm uses the reference
    /// eps of 1e-3. The contract itself (steps, learning rate, strict decrease) is unchanged.
    /// </summary>
    protected virtual int[] LossReductionInputShape => InputShape;

    /// <summary>
    /// Creates a deterministic pseudo-random image in [0, 1], the range the detector
    /// preprocessing expects.
    /// </summary>
    protected Tensor<T> CreateRandomImage(Random rng, int[]? shape = null)
    {
        var tensor = new Tensor<T>(shape ?? InputShape);
        for (int i = 0; i < tensor.Length; i++)
        {
            tensor[i] = ToT(rng.NextDouble());
        }

        return tensor;
    }

    /// <summary>
    /// Creates a target tensor shaped like the model output, for the training invariants.
    /// </summary>
    /// <summary>
    /// The model's output in training mode: the output set a raw training step regresses. A detector whose backbone
    /// normalizes with BatchNorm picks that set (its surviving proposals) with the batch's statistics while training and
    /// with the running statistics in inference, so the inference output can have a different length.
    /// </summary>
    protected static Tensor<T> TrainingModePrediction(IFullModel<T, Tensor<T>, Tensor<T>> model, Tensor<T> image)
    {
        if (model is not AiDotNet.ComputerVision.VisionTaskModelBase<T> vision) return model.Predict(image);
        vision.SetTrainingMode(true);
        try
        {
            return vision.Predict(image);
        }
        finally
        {
            vision.SetTrainingMode(false);
        }
    }

    protected Tensor<T> CreateTargetLike(Tensor<T> output, Random rng)
    {
        var target = new Tensor<T>(output._shape);
        for (int i = 0; i < target.Length; i++)
        {
            target[i] = ToT(rng.NextDouble());
        }

        return target;
    }


    /// <summary>
    /// Runs one forward pass so lazy layers resolve their shapes.
    /// </summary>
    /// <remarks>
    /// The convolutions behind the <c>Conv2D</c> adapter infer their input depth on first
    /// <c>Forward</c> and report NO trainable parameters until they have. Reading
    /// <c>GetParameters()</c> on a freshly constructed model therefore sees the backbone only, and
    /// the count grows the moment anything runs a forward - which would make a before/after
    /// parameter comparison compare two different lengths.
    /// </remarks>
    protected void WarmUp(IFullModel<T, Tensor<T>, Tensor<T>> model, Random rng)
        => model.Predict(CreateRandomImage(rng));

    private static Vector<T> ParametersOf(IFullModel<T, Tensor<T>, Tensor<T>> model)
        => ((IParameterizable<T, Tensor<T>, Tensor<T>>)model).GetParameters();

    [ScaledFact(120000)]
    public async Task ForwardPass_ShouldProduceFiniteOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();

        var output = model.Predict(CreateRandomImage(rng));

        Assert.True(output.Length > 0, "Model produced an empty output tensor.");
        for (int i = 0; i < output.Length; i++)
        {
            double value = ToD(output[i]);
            Assert.False(double.IsNaN(value), $"Output[{i}] is NaN.");
            Assert.False(double.IsInfinity(value), $"Output[{i}] is Infinity.");
        }
    }

    [ScaledFact(120000)]
    public async Task Predict_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var image = CreateRandomImage(rng);

        var first = model.Predict(image);
        var second = model.Predict(image);

        Assert.Equal(first.Length, second.Length);
        for (int i = 0; i < first.Length; i++)
        {
            Assert.Equal(ToD(first[i]), ToD(second[i]), 10);
        }
    }

    [ScaledFact(120000)]
    public async Task DifferentInputs_ShouldProduceDifferentOutputs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();

        var first = model.Predict(CreateRandomImage(rng));
        var second = model.Predict(CreateRandomImage(rng));

        // A model whose output ignores its input is not reading the image at all - the failure
        // mode a constant-returning stub would show. A two-stage detector's output length depends on
        // how many proposals survive, so a different LENGTH already proves input dependence.
        bool anyDifference = first.Length != second.Length;
        for (int i = 0; i < first.Length && !anyDifference; i++)
        {
            if (Math.Abs(ToD(first[i]) - ToD(second[i])) > 1e-12)
            {
                anyDifference = true;
            }
        }

        Assert.True(anyDifference, "Two different images produced byte-identical output.");
    }

    [ScaledFact(120000)]
    public async Task Parameters_ShouldBeNonEmpty()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        WarmUp(model, rng);

        Assert.True(ParametersOf(model).Length > 0, "Model reports no trainable parameters.");
    }

    [ScaledFact(120000)]
    public async Task Metadata_ShouldExist()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        using var model = CreateModel();

        Assert.NotNull(model.GetModelMetadata());
    }

    [ScaledFact(120000)]
    public async Task Clone_ShouldProduceIdenticalOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var image = CreateRandomImage(rng);

        var clone = model.Clone();

        var original = model.Predict(image);
        var copied = clone.Predict(image);

        Assert.Equal(original.Length, copied.Length);
        for (int i = 0; i < original.Length; i++)
        {
            Assert.Equal(ToD(original[i]), ToD(copied[i]), 10);
        }
    }

    [ScaledFact(120000)]
    public async Task Clone_ShouldNotShareParameterStorage()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        WarmUp(model, rng);

        var before = ParametersOf(model);
        Assert.True(before.Length > 0, "Model reports no trainable parameters.");

        var clone = model.Clone();

        // Perturb the CLONE. A clone that shares weight storage with its original - the classic
        // MemberwiseClone shallow copy - will drag the original along with it, and every
        // downstream user who cloned a model to fine-tune it would silently corrupt the source.
        var mutated = new Vector<T>(before.Length);
        for (int i = 0; i < before.Length; i++)
        {
            mutated[i] = NumOps.Add(before[i], ToT(1.0));
        }

        ((IParameterizable<T, Tensor<T>, Tensor<T>>)clone).SetParameters(mutated);

        var cloneAfter = ParametersOf(clone);
        Assert.Equal(mutated.Length, cloneAfter.Length);
        for (int i = 0; i < mutated.Length; i++)
        {
            Assert.Equal(ToD(mutated[i]), ToD(cloneAfter[i]), 10);
        }

        var after = ParametersOf(model);
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
        {
            Assert.Equal(ToD(before[i]), ToD(after[i]), 10);
        }
    }

    [ScaledFact(120000)]
    public async Task WithParameters_ShouldRoundTripTheParameterVector()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        WarmUp(model, rng);

        var original = ParametersOf(model);
        var restored = ParametersOf(model.WithParameters(original));

        Assert.Equal(original.Length, restored.Length);
        for (int i = 0; i < original.Length; i++)
        {
            Assert.Equal(ToD(original[i]), ToD(restored[i]), 10);
        }
    }

    // Clone and DeepCopy are separate entry points on IFullModel, and a model can override one
    // without the other, so the clone invariants above do not vouch for DeepCopy.
    [ScaledFact(120000)]
    public async Task DeepCopy_ShouldPredictIdenticallyAndBeIndependent()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var image = CreateRandomImage(rng);
        WarmUp(model, rng);

        var copy = model.DeepCopy();

        var original = model.Predict(image);
        var copied = copy.Predict(image);
        Assert.Equal(original.Length, copied.Length);
        for (int i = 0; i < original.Length; i++)
        {
            Assert.Equal(ToD(original[i]), ToD(copied[i]), 10);
        }

        var before = ParametersOf(model);
        Assert.True(before.Length > 0, "Model reports no trainable parameters.");

        var mutated = new Vector<T>(before.Length);
        for (int i = 0; i < before.Length; i++)
        {
            mutated[i] = NumOps.Add(before[i], ToT(1.0));
        }

        ((IParameterizable<T, Tensor<T>, Tensor<T>>)copy).SetParameters(mutated);

        var after = ParametersOf(model);
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
        {
            Assert.Equal(ToD(before[i]), ToD(after[i]), 10);
        }
    }

    // =====================================================
    // CONTRACT: Fitted State Lives Outside The Arena
    // An engine op run under an active TensorArena returns arena scratch, which the arena reissues
    // after Reset/Dispose. Fitted state built that way is silently overwritten by a later step, so
    // after training (and a predict, which builds any lazy state) nothing persistent may still sit
    // in arena memory. See ArenaResidency.
    // =====================================================

    [ScaledFact(300000)]
    public async Task TrainedUnderArena_KeepsNoFittedStateInArenaMemory()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();

        var image = CreateRandomImage(rng);
        WarmUp(model, rng);
        for (int step = 0; step < TrainingIterations; step++)
            model.Train(image, CreateTargetLike(TrainingModePrediction(model, image), rng));
        model.Predict(image);

        var failure = ArenaResidency.Describe(model);
        Assert.True(failure is null, failure);
    }

    [ScaledFact(300000)]
    public async Task Train_ShouldChangeParameters()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();

        var image = CreateRandomImage(rng);
        WarmUp(model, rng);

        var before = ParametersOf(model);
        Assert.True(before.Length > 0, "Model reports no trainable parameters.");

        for (int step = 0; step < TrainingIterations; step++)
        {
            // Re-derive the target each step: a two-stage detector's output length follows its
            // proposals, which move once its weights do.
            model.Train(image, CreateTargetLike(TrainingModePrediction(model, image), rng));
        }

        var after = ParametersOf(model);
        Assert.Equal(before.Length, after.Length);

        bool anyChange = false;
        for (int i = 0; i < before.Length && !anyChange; i++)
        {
            if (Math.Abs(ToD(before[i]) - ToD(after[i])) > 1e-12)
            {
                anyChange = true;
            }
        }

        Assert.True(
            anyChange,
            "Train() left every parameter untouched. The model cannot learn: either the training "
            + "step is a no-op or no gradient reaches the parameters.");
    }

    /// <summary>
    /// Training must lower the loss it optimises, not merely move the weights.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="Train_ShouldChangeParameters"/> passes the moment ANY parameter moves - including
    /// when a severed tape leaves everything but the output head untrained, or when the step goes
    /// the wrong way. This asserts the step actually descends.
    /// </para>
    /// <para>
    /// The loss compared is the one the model's own training step reports (<c>GetLastLoss</c>, measured
    /// before each update): mean squared error for most models, teacher-forced cross-entropy for
    /// TrOCR. The first step's value is the loss at the initial weights; one more step after
    /// <see cref="LossReductionIterations"/> updates reports the loss at the trained weights.
    /// </para>
    /// <para>
    /// The target is all zeros - the one target whose loss means the same thing at every output
    /// length: a two-stage detector's output grows and shrinks with its proposal count as training
    /// moves the weights, and a random target would be redrawn each step. The same image is used
    /// throughout.
    /// </para>
    /// </remarks>
    [ScaledFact(300000)]
    public async Task Train_ShouldReduceLoss()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var image = CreateRandomImage(rng, LossReductionInputShape);

        var losses = new List<double>();
        var lengths = new List<int>();
        for (int step = 0; step <= LossReductionIterations; step++)
        {
            var prediction = TrainingModePrediction(model, image);
            lengths.Add(prediction.Length);
            model.Train(image, new Tensor<T>(prediction._shape));
            losses.Add(LastTrainingLoss(model));
        }

        double before = losses[0];
        double after = losses[losses.Count - 1];
        Assert.False(double.IsNaN(after) || double.IsInfinity(after), $"Loss is {after} after training.");

        bool fixedSupport = true;
        for (int i = 1; i < lengths.Count && fixedSupport; i++)
        {
            fixedSupport = lengths[i] == lengths[0];
        }

        if (fixedSupport)
        {
            Assert.True(
                after < before,
                $"{LossReductionIterations} training steps toward a zero target did not lower the training "
                + $"loss: {before:G6} before, {after:G6} after. The step is not descending the loss - a "
                + "sign error, a learning rate that overshoots, or gradients reaching the wrong tensors.");
            return;
        }

        // A two-stage detector chooses its own output set: the proposals that survive the region
        // network move as its weights do, so consecutive steps do not score the same quantity (a
        // Faster R-CNN run at this size produced 123,112 then 123,521 then 121,067 outputs). One
        // first-versus-last comparison is not well posed for that, and these models never wire
        // Options.RandomSeed into their layers, so their initial weights - and therefore the
        // proposals - differ from run to run: this fixture failed and then passed unchanged on a
        // rerun. Assert the trend instead: the second half
        // of the run must average below the first. A model that does not train at all still fails,
        // because its loss cannot drift downward across half the run.
        int half = losses.Count / 2;
        double firstHalf = 0, secondHalf = 0;
        for (int i = 0; i < half; i++)
        {
            firstHalf += losses[i];
            secondHalf += losses[losses.Count - 1 - i];
        }

        firstHalf /= half;
        secondHalf /= half;
        Assert.True(
            secondHalf < firstHalf,
            $"The training loss did not trend down over {LossReductionIterations} steps toward a zero "
            + $"target: first half averaged {firstHalf:G6}, second half {secondHalf:G6} "
            + $"(per-step losses {string.Join(", ", losses)}; output lengths {string.Join(", ", lengths)}). "
            + "The step is not descending the loss - a sign error, a learning rate that overshoots, or "
            + "gradients reaching the wrong tensors.");
    }

    /// <summary>
    /// Number of updates <see cref="Train_ShouldReduceLoss"/> makes before measuring.
    /// </summary>
    protected virtual int LossReductionIterations => 3;

    private double LastTrainingLoss(IFullModel<T, Tensor<T>, Tensor<T>> model) => model switch
    {
        AiDotNet.ComputerVision.Detection.ObjectDetection.ObjectDetectorBase<T> detector => ToD(detector.GetLastLoss()),
        AiDotNet.ComputerVision.Detection.TextDetection.TextDetectorBase<T> textDetector => ToD(textDetector.GetLastLoss()),
        AiDotNet.ComputerVision.OCR.OCRBase<T> recognizer => ToD(recognizer.GetLastLoss()),
        _ => throw new InvalidOperationException($"{model.GetType().Name} does not report a training loss."),
    };

    [ScaledFact(300000)]
    public async Task Train_ShouldProduceFinitePredictions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();

        var image = CreateRandomImage(rng);
        for (int step = 0; step < TrainingIterations; step++)
        {
            model.Train(image, CreateTargetLike(TrainingModePrediction(model, image), rng));
        }

        var output = model.Predict(image);
        for (int i = 0; i < output.Length; i++)
        {
            double value = ToD(output[i]);
            Assert.False(double.IsNaN(value), $"Output[{i}] is NaN after training.");
            Assert.False(double.IsInfinity(value), $"Output[{i}] is Infinity after training.");
        }
    }

    // =====================================================
    // REGISTRATION AUDIT
    // The parameter registry is the single source of truth for GetParameters, Serialize, DeepCopy
    // AND training: the trainer updates exactly the registry's live trainable chunks. So a weight the
    // registry cannot see is silently never saved, cloned or trained. These two invariants close
    // that loop from both sides.
    // =====================================================

    /// <summary>
    /// Stable ids of registered trainable tensors that legitimately receive no gradient from the
    /// model's forward pass (for example a training-only auxiliary head). Empty by default: an
    /// unexplained untouched weight is a defect.
    /// </summary>
    protected virtual IReadOnlyCollection<string> ParametersUnusedByForward => System.Array.Empty<string>();

    [ScaledFact(180000)]
    public async Task EveryTrainableLayerTensor_ShouldBeRegisteredLive()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        WarmUp(model, rng);

        var registered = new HashSet<Tensor<T>>(ReferenceComparer.Instance);
        foreach (var chunk in ((ModelBase<T, Tensor<T>, Tensor<T>>)model).GetParameterStateChunks())
        {
            if (chunk.Role == ParameterSlotRole.Trainable && chunk.IsWritableInPlace)
            {
                registered.Add(chunk.Tensor);
            }
        }

        var missing = new List<string>();
        foreach (var (path, layer) in ReachableTrainableLayers(model))
        {
            var tensors = layer.GetTrainableParameters();
            for (int i = 0; i < tensors.Count; i++)
            {
                if (tensors[i] is not null && tensors[i].Length > 0 && !registered.Contains(tensors[i]))
                {
                    missing.Add($"{path} ({layer.GetType().Name}) tensor #{i} [{string.Join(",", tensors[i].Shape.ToArray())}]");
                }
            }
        }

        Assert.True(
            missing.Count == 0,
            $"{missing.Count} trainable layer tensor(s) are reachable from the model but are not live, "
            + "trainable chunks of its parameter registry, so they are never saved, cloned or trained:\n  "
            + string.Join("\n  ", missing.Take(25)));
    }

    [ScaledFact(300000)]
    public async Task Train_ShouldUpdateEveryRegisteredTrainableTensor()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();

        var image = CreateRandomImage(rng);
        var target = CreateTargetLike(TrainingModePrediction(model, image), rng);

        var chunks = ((ModelBase<T, Tensor<T>, Tensor<T>>)model).GetParameterStateChunks()
            .Where(c => c.Role == ParameterSlotRole.Trainable && c.IsWritableInPlace && c.Tensor.Length > 0)
            .ToList();
        Assert.NotEmpty(chunks);

        var before = chunks.Select(c => { var snap = new double[c.Tensor.Length]; for (int i = 0; i < snap.Length; i++) snap[i] = ToD(c.Tensor[i]); return snap; }).ToList();
        // A tensor may legitimately see an exactly-zero gradient on the FIRST step when the reference
        // initialization zeroes whatever is downstream of it: DINO's box MLP starts with a zero last layer
        // and MSDeformAttn with zero offset and attention-weight projections, so the layers feeding them
        // move only from the second step on. Only a tensor that is still unmoved after two steps is dead.
        var untouched = new List<string>();
        for (int step = 1; step <= 2; step++)
        {
            model.Train(image, target);
            untouched.Clear();
            for (int k = 0; k < chunks.Count; k++)
            {
                if (ParametersUnusedByForward.Contains(chunks[k].StableId))
                {
                    continue;
                }

                var after = chunks[k].Tensor;
                bool moved = false;
                for (int i = 0; i < after.Length && !moved; i++)
                {
                    moved = ToD(after[i]) != before[k][i];
                }

                if (!moved)
                {
                    untouched.Add($"{chunks[k].StableId} [{string.Join(",", after.Shape.ToArray())}]");
                }
            }

            if (untouched.Count == 0)
            {
                break;
            }
        }

        Assert.True(
            untouched.Count == 0,
            $"{untouched.Count} of {chunks.Count} registered trainable tensors did not move after two "
            + "training steps. Either no gradient reaches them (the forward pass severs the autodiff tape "
            + "upstream of them) or they are dead weights the forward never reads:\n  "
            + string.Join("\n  ", untouched.Take(25)));
    }

    private static IEnumerable<(string Path, ITrainableLayer<T> Layer)> ReachableTrainableLayers(object root)
    {
        var seen = new HashSet<object>(ReferenceComparer.Instance);
        var found = new List<(string, ITrainableLayer<T>)>();
        Walk(root, root.GetType().Name, found, seen, 0);
        return found;
    }

    private static void Walk(object? node, string path, List<(string, ITrainableLayer<T>)> found, HashSet<object> seen, int depth)
    {
        if (node is null || depth > 14 || !seen.Add(node))
        {
            return;
        }

        if (node is ITrainableLayer<T> layer)
        {
            // Composite layers own their sub-layers' tensors through their own
            // GetTrainableParameters, so the walk stops at the first layer it meets.
            found.Add((path, layer));
            return;
        }

        if (node is IEnumerable sequence and not string)
        {
            int index = 0;
            foreach (var element in sequence)
            {
                if (element is not null && !IsLeaf(element.GetType()))
                {
                    Walk(element, $"{path}[{index}]", found, seen, depth + 1);
                }

                index++;
            }

            return;
        }

        for (var type = node.GetType(); type is not null && IsAiDotNetType(type); type = type.BaseType)
        {
            foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (IsLeaf(field.FieldType))
                {
                    continue;
                }

                Walk(field.GetValue(node), $"{path}.{field.Name}", found, seen, depth + 1);
            }
        }
    }

    private static bool IsAiDotNetType(Type type)
        => type.Namespace is not null
        && type.Namespace.StartsWith("AiDotNet", StringComparison.Ordinal)
        && !type.Namespace.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal);

    private static bool IsLeaf(Type type)
        => type.IsPrimitive || type.IsEnum || type == typeof(string) || typeof(Delegate).IsAssignableFrom(type)
        || (type.Namespace is not null && type.Namespace.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal)
            && !typeof(ITrainableLayer<T>).IsAssignableFrom(type));

    private sealed class ReferenceComparer : IEqualityComparer<object>, IEqualityComparer<Tensor<T>>
    {
        public static readonly ReferenceComparer Instance = new();

        bool IEqualityComparer<object>.Equals(object? x, object? y) => ReferenceEquals(x, y);

        int IEqualityComparer<object>.GetHashCode(object obj) => RuntimeHelpers.GetHashCode(obj);

        public bool Equals(Tensor<T>? x, Tensor<T>? y) => ReferenceEquals(x, y);

        public int GetHashCode(Tensor<T> obj) => RuntimeHelpers.GetHashCode(obj);
    }
}
