using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ReinforcementLearning.RewardShaping;

/// <summary>
/// Potential-based reward shaping (Ng, Harada and Russell, "Policy invariance under reward transformations", ICML 1999):
/// <c>r' = r + gamma * Phi(s') - Phi(s)</c>, with <c>Phi(s') = 0</c> when <c>s'</c> is terminal.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>Shaping of this form is the only kind that leaves the optimal policy unchanged for every MDP: each optimal
/// action value moves by exactly <c>-Phi(s)</c>, which no choice of action can affect. With a teacher's value estimate
/// as <c>Phi</c> (see <see cref="TeacherValuePotential{T}"/>), the agent gets dense feedback from the teacher without
/// being told to copy it. The discount must be the agent's own.</para>
/// <para><b>For Beginners:</b> The agent is paid a small bonus for moving to a state the teacher rates higher and a
/// small penalty for moving to one it rates lower. The bonuses cancel out over any whole path, so the best strategy
/// stays the same, but learning it gets much easier.</para>
/// <para>Reference: Ng, Harada and Russell, ICML 1999,
/// https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf.</para>
/// </remarks>
internal class PotentialBasedRewardShaper<T> : IRewardShaper<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Creates the shaper.
    /// </summary>
    /// <param name="potential">The potential <c>Phi</c>.</param>
    /// <param name="discountFactor">The agent's discount <c>gamma</c>, in <c>[0, 1]</c>.</param>
    public PotentialBasedRewardShaper(IStatePotential<T> potential, double discountFactor)
    {
        Potential = potential ?? throw new ArgumentNullException(nameof(potential));
        if (double.IsNaN(discountFactor) || discountFactor < 0.0 || discountFactor > 1.0)
            throw new ArgumentOutOfRangeException(nameof(discountFactor), discountFactor, "Must be in [0, 1].");
        DiscountFactor = discountFactor;
    }

    /// <summary>Gets the potential <c>Phi</c>.</summary>
    public IStatePotential<T> Potential { get; }

    /// <summary>Gets the discount <c>gamma</c>.</summary>
    public double DiscountFactor { get; }

    /// <inheritdoc />
    public Tensor<T> Shape(
        Tensor<T> rewards,
        Tensor<T> observations,
        Tensor<T> nextObservations,
        Tensor<T> dones,
        Tensor<T>? privileged = null,
        Tensor<T>? nextPrivileged = null)
    {
        if (rewards is null) throw new ArgumentNullException(nameof(rewards));
        if (observations is null) throw new ArgumentNullException(nameof(observations));
        if (nextObservations is null) throw new ArgumentNullException(nameof(nextObservations));
        if (dones is null) throw new ArgumentNullException(nameof(dones));
        if ((privileged is null) != (nextPrivileged is null))
            throw new ArgumentException("Privileged features must be given for both s and s', or for neither.", nameof(privileged));

        int rows = rewards.Length;
        if (dones.Length != rows)
            throw new ArgumentException($"{dones.Length} done flags for {rows} rewards.", nameof(dones));
        // d * (1 - d) is zero exactly for d in {0, 1}; any other flag (or NaN) makes the sum nonzero or NaN.
        var flatDones = Engine.Reshape(dones, new[] { rows });
        double invalid = rows == 0 ? 0.0 : NumOps.ToDouble(Engine.ReduceSum(
            Engine.TensorAbs(Engine.TensorMultiply(flatDones, Engine.TensorSubtract(Engine.TensorOnesLike(flatDones), flatDones))),
            new[] { 0 }, keepDims: false).GetFlat(0));
        if (!(invalid == 0.0))
            throw new ArgumentException("Done flags must be 0 (continuing) or 1 (terminal).", nameof(dones));

        using var _ = new NoGradScope<T>();
        var phi = Flat(Potential.Evaluate(observations, privileged), rows, nameof(observations));
        var nextPhi = Flat(Potential.Evaluate(nextObservations, nextPrivileged), rows, nameof(nextObservations));
        var flatRewards = Engine.Reshape(rewards, new[] { rows });
        // Phi(s') is selected, not multiplied by (1 - done): 0 * NaN is NaN, and a terminal row must not read Phi(s').
        var terminal = Engine.TensorGreaterThan(Engine.Reshape(dones, new[] { rows }), NumOps.Zero);
        var continuing = Engine.TensorWhere(terminal, Engine.TensorZerosLike(nextPhi), nextPhi);

        // r + gamma * (done ? 0 : Phi(s')) - Phi(s)
        var bonus = Engine.TensorAddScaled(continuing, phi, NumOps.FromDouble(DiscountFactor), NumOps.FromDouble(-1.0));
        return Engine.TensorAdd(flatRewards, bonus);
    }

    /// <summary>
    /// Shapes one transition's reward, for agents that store experience one step at a time.
    /// </summary>
    /// <param name="reward">The environment reward.</param>
    /// <param name="state">The state <c>s</c>.</param>
    /// <param name="nextState">The next state <c>s'</c>.</param>
    /// <param name="done">Whether <c>s'</c> is terminal.</param>
    /// <param name="privileged">Privileged features of <c>s</c>, or null.</param>
    /// <param name="nextPrivileged">Privileged features of <c>s'</c>, or null.</param>
    /// <returns>The shaped reward.</returns>
    public T ShapeTransition(T reward, Vector<T> state, Vector<T> nextState, bool done,
        Vector<T>? privileged = null, Vector<T>? nextPrivileged = null)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (nextState is null) throw new ArgumentNullException(nameof(nextState));
        var shaped = Shape(
            new Tensor<T>(new[] { reward }, new[] { 1 }),
            Row(state),
            Row(nextState),
            new Tensor<T>(new[] { done ? NumOps.One : NumOps.Zero }, new[] { 1 }),
            privileged is null ? null : Row(privileged),
            nextPrivileged is null ? null : Row(nextPrivileged));
        return shaped.GetFlat(0);
    }

    private static Tensor<T> Row(Vector<T> vector) => Tensor<T>.FromVector(vector, new[] { 1, vector.Length });

    private static Tensor<T> Flat(Tensor<T> values, int rows, string name)
    {
        if (values.Length != rows)
            throw new ArgumentException($"The potential returned {values.Length} values for {rows} states.", name);
        return Engine.Reshape(values, new[] { rows });
    }
}
