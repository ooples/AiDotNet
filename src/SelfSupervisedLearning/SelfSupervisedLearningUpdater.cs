using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// The optimizer of self-supervised pretraining: SGD, Adam, AdamW, LARS and LAMB with the update rules of the methods' published
/// code. It keeps its state by parameter, so it can be copied with the method and written to a checkpoint.
/// </summary>
/// <remarks>
/// The library's optimizers place some terms differently (LARS adds the decay to the norms separately and takes the learning rate
/// into the momentum), have no rate or decay per parameter, and count one step for all parameters.
/// </remarks>
internal sealed class SelfSupervisedLearningUpdater<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private sealed class State
    {
        internal int Steps;
        internal Tensor<T>? First;
        internal Tensor<T>? Second;
    }

    /// <summary>The values of one step.</summary>
    internal sealed record Settings(SelfSupervisedLearningOptimizerType Type, double WeightDecay,
        bool ExcludeBiasAndNormalization, double Momentum, bool RateInsideMomentum, double Beta1,
        double Beta2, double ClipNorm, bool ClipPerParameter);

    private const double TrustCoefficient = 0.001;
    private readonly Dictionary<Tensor<T>, State> _states = new(TensorReferenceComparer<Tensor<T>>.Instance);

    internal void Step(IReadOnlyList<(Tensor<T> Parameter, Tensor<T> Gradient, double Rate)> updates, Settings settings,
        IEnumerable<IReadOnlyList<Tensor<T>>>? clippedTogether = null)
    {
        using var noGrad = new NoGradScope<T>();
        double shared = settings.ClipNorm > 0 && !settings.ClipPerParameter
            ? ClipFactor(Math.Sqrt(updates.Sum(update => SquaredNorm(update.Gradient))), settings.ClipNorm)
            : 1;
        var joint = new Dictionary<Tensor<T>, double>(TensorReferenceComparer<Tensor<T>>.Instance);
        if (settings.ClipNorm > 0 && settings.ClipPerParameter && clippedTogether is not null)
        {
            var gradientOf = updates.ToDictionary(update => update.Parameter, update => update.Gradient, TensorReferenceComparer<Tensor<T>>.Instance);
            foreach (var group in clippedTogether)
            {
                double factor = ClipFactor(Math.Sqrt(group.Where(gradientOf.ContainsKey).Sum(tensor => SquaredNorm(gradientOf[tensor]))), settings.ClipNorm);
                foreach (var tensor in group) joint[tensor] = factor;
            }
        }

        foreach (var (parameter, given, rate) in updates)
        {
            double clip = settings.ClipNorm > 0 && settings.ClipPerParameter
                ? joint.TryGetValue(parameter, out double together) ? together : ClipFactor(Math.Sqrt(SquaredNorm(given)), settings.ClipNorm)
                : shared;
            var gradient = clip < 1 ? Scale(given, clip) : given;
            if (!_states.TryGetValue(parameter, out var state)) _states[parameter] = state = new State();
            state.Steps++;
            bool excluded = parameter.Rank <= 1 && settings.ExcludeBiasAndNormalization;
            Update(parameter, gradient, state, settings, rate, excluded ? 0 : settings.WeightDecay, adapt: !excluded);
        }
    }

    private static void Update(Tensor<T> parameter, Tensor<T> gradient, State state, Settings settings, double rate, double decay, bool adapt)
    {
        switch (settings.Type)
        {
            case SelfSupervisedLearningOptimizerType.SGD:
            case SelfSupervisedLearningOptimizerType.LARS:
            {
                if (decay > 0) gradient = AddScaled(gradient, parameter, decay);
                double trust = settings.Type == SelfSupervisedLearningOptimizerType.LARS && adapt ? Trust(parameter, gradient, TrustCoefficient) : 1;
                var step = Scale(gradient, settings.RateInsideMomentum ? trust * rate : trust);
                state.First = state.First is null ? step.Clone() : Engine.TensorAdd(Scale(state.First, settings.Momentum), step);
                Engine.TensorSubtractInPlace(parameter, settings.RateInsideMomentum ? state.First : Scale(state.First, rate));
                return;
            }

            case SelfSupervisedLearningOptimizerType.Adam:
            case SelfSupervisedLearningOptimizerType.AdamW:
            case SelfSupervisedLearningOptimizerType.LAMB:
            {
                bool lamb = settings.Type == SelfSupervisedLearningOptimizerType.LAMB;
                if (settings.Type == SelfSupervisedLearningOptimizerType.Adam && decay > 0) gradient = AddScaled(gradient, parameter, decay);
                var squared = Engine.TensorMultiply(gradient, gradient);
                state.First = Average(state.First, gradient, settings.Beta1);
                state.Second = Average(state.Second, squared, settings.Beta2);
                double first = 1 - Math.Pow(settings.Beta1, state.Steps), second = 1 - Math.Pow(settings.Beta2, state.Steps);
                var root = Engine.TensorAddScalar(
                    Scale(Engine.TensorSqrt(state.Second), 1 / Math.Sqrt(second)), NumOps.FromDouble(lamb ? 1e-6 : 1e-8));
                var step = Scale(Engine.TensorDivide(state.First, root), 1 / first);
                if (!lamb)
                {
                    if (settings.Type == SelfSupervisedLearningOptimizerType.AdamW && decay > 0)
                        Engine.TensorSubtractInPlace(parameter, Scale(parameter, rate * decay));
                    Engine.TensorSubtractInPlace(parameter, Scale(step, rate));
                    return;
                }

                if (decay > 0) step = AddScaled(step, parameter, decay);
                Engine.TensorSubtractInPlace(parameter, Scale(step, rate * (adapt ? Trust(parameter, step, 1) : 1)));
                return;
            }

            default:
                throw new ArgumentOutOfRangeException(nameof(settings), settings.Type, "Unknown optimizer.");
        }
    }

    // The factor torch.nn.utils.clip_grad_norm_ applies.
    private static double ClipFactor(double norm, double limit) => Math.Min(1, limit / (norm + 1e-6));

    private static double Trust(Tensor<T> parameter, Tensor<T> step, double coefficient)
    {
        double weight = Math.Sqrt(SquaredNorm(parameter)), change = Math.Sqrt(SquaredNorm(step));
        return weight > 0 && change > 0 ? coefficient * weight / change : 1;
    }

    private static double SquaredNorm(Tensor<T> tensor) => NumOps.ToDouble(Engine.TensorSum(Engine.TensorMultiply(tensor, tensor)));

    private static Tensor<T> Scale(Tensor<T> tensor, double factor) => Engine.TensorMultiplyScalar(tensor, NumOps.FromDouble(factor));

    private static Tensor<T> AddScaled(Tensor<T> tensor, Tensor<T> other, double factor) => Engine.TensorAdd(tensor, Scale(other, factor));

    private static Tensor<T> Average(Tensor<T>? average, Tensor<T> value, double beta)
        => average is null ? Scale(value, 1 - beta) : Engine.TensorAdd(Scale(average, beta), Scale(value, 1 - beta));

    /// <summary>Copies the state for a copied model whose parameters are given in the same order.</summary>
    internal SelfSupervisedLearningUpdater<T> CopyFor(IReadOnlyList<Tensor<T>> from, IReadOnlyList<Tensor<T>> to)
    {
        var copy = new SelfSupervisedLearningUpdater<T>();
        for (int i = 0; i < from.Count; i++)
            if (_states.TryGetValue(from[i], out var state))
                copy._states[to[i]] = new State { Steps = state.Steps, First = state.First?.Clone(), Second = state.Second?.Clone() };
        return copy;
    }

    internal void Write(BinaryWriter writer, IReadOnlyList<Tensor<T>> parameters)
    {
        writer.Write(parameters.Count);
        foreach (var parameter in parameters)
        {
            _states.TryGetValue(parameter, out var state);
            writer.Write(state?.Steps ?? 0);
            foreach (var tensor in new[] { state?.First, state?.Second })
            {
                writer.Write(tensor is not null);
                if (tensor is not null) MethodState.Write(writer, tensor);
            }
        }
    }

    internal void Read(BinaryReader reader, IReadOnlyList<Tensor<T>> parameters)
    {
        int count = reader.ReadInt32();
        if (count != parameters.Count)
            throw new InvalidDataException($"The state holds {count} parameters; the method has {parameters.Count}.");
        _states.Clear();
        foreach (var parameter in parameters)
        {
            var state = new State { Steps = reader.ReadInt32() };
            if (reader.ReadBoolean()) MethodState.Read(reader, state.First = new Tensor<T>(parameter.Shape.ToArray()));
            if (reader.ReadBoolean()) MethodState.Read(reader, state.Second = new Tensor<T>(parameter.Shape.ToArray()));
            if (state.Steps > 0) _states[parameter] = state;
        }
    }
}

/// <summary>Writes and reads the tensors of a method's state, always as 8-byte numbers.</summary>
internal static class MethodState
{
    internal static void Write<T>(BinaryWriter writer, Tensor<T> tensor)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var values = tensor.Contiguous().AsSpan();
        writer.Write(values.Length);
        for (int i = 0; i < values.Length; i++) writer.Write(numOps.ToDouble(values[i]));
    }

    internal static void Read<T>(BinaryReader reader, Tensor<T> tensor)
    {
        int length = reader.ReadInt32();
        if (length != tensor.Length)
            throw new InvalidDataException($"The state holds {length} values where the method has {tensor.Length}. It belongs to another configuration.");
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = reader.ReadDouble();
        ConversionsHelper.FromDoubles<T>(values, tensor.AsWritableSpan());
        AiDotNetEngine.Current.InvalidatePersistentTensor(tensor);
    }
}
