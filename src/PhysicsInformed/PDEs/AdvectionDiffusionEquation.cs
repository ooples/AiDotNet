using System;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.PhysicsInformed.PDEs
{
    /// <summary>
    /// Represents the Advection-Diffusion Equation:
    /// ∂c/∂t + v·∇c = D∇²c + S
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <remarks>
    /// For Beginners:
    /// The Advection-Diffusion equation models the transport of a substance (like heat,
    /// pollutants, or chemicals) by both fluid flow (advection) and random molecular
    /// motion (diffusion).
    ///
    /// Variables:
    /// - c(x,y,t) or c(x,t) = Concentration of the transported quantity
    /// - v = (vₓ, vᵧ) = Velocity field (how fast the fluid flows)
    /// - D = Diffusion coefficient (how fast the substance spreads randomly)
    /// - S = Source/sink term (where substance is added or removed)
    ///
    /// Physical Interpretation:
    /// - Advection: The substance is carried along by the flowing fluid (like leaves in a river)
    /// - Diffusion: The substance spreads from high to low concentration (like a drop of ink in water)
    /// - The equation combines both effects
    ///
    /// Dimensionless Numbers:
    /// - Péclet number (Pe = vL/D) measures advection vs diffusion strength
    ///   * Pe >> 1: Advection dominates (sharp fronts)
    ///   * Pe &lt;&lt; 1: Diffusion dominates (smooth profiles)
    ///
    /// Applications:
    /// - Environmental engineering (pollution transport in air/water)
    /// - Chemical engineering (reactor design)
    /// - Hydrology (groundwater contamination)
    /// - Heat transfer in moving fluids
    /// - Drug delivery in blood flow
    ///
    /// Example: Smoke dispersing from a chimney is advected by wind while
    /// simultaneously diffusing into the surrounding air.
    /// </remarks>
    public class AdvectionDiffusionEquation<T> : PDESpecificationBase<T>, IPDEResidualGradient<T>
    {
        private readonly T _diffusionCoeff;
        private readonly T[] _velocity;
        private readonly T _sourceTerm;

        /// <summary>
        /// Initializes a new instance of the Advection-Diffusion Equation.
        /// </summary>
        /// <param name="options">The equation's configuration; null uses the defaults (1D, D = 0.1, v = 1, S = 0).
        /// The number of <see cref="AdvectionDiffusionOptions{T}.Velocity"/> components sets the spatial
        /// dimension (1 to 3).</param>
        /// <exception cref="ArgumentOutOfRangeException">The options fail
        /// <see cref="AdvectionDiffusionOptions{T}.Validate"/>.</exception>
        /// <remarks>
        /// One options-based constructor replaces the former 1D and 2D overloads: with those, the natural 2D call
        /// <c>(D, vx, vy)</c> bound to the 1D constructor and silently read <c>vy</c> as the source term.
        /// </remarks>
        public AdvectionDiffusionEquation(AdvectionDiffusionOptions<T>? options = null)
        {
            options ??= new AdvectionDiffusionOptions<T>();
            options.Validate();

            _diffusionCoeff = options.DiffusionCoefficient;
            _velocity = (T[])options.Velocity.Clone();
            _sourceTerm = options.SourceTerm;
        }

        /// <summary>The number of spatial dimensions (the velocity's length); time is the input after them.</summary>
        private int SpatialDimension => _velocity.Length;

        /// <inheritdoc/>
        /// <remarks>The residual c_t + v . grad c - D laplacian c - S.</remarks>
        public override Tensor<T> ComputeTapeResidual(Tensor<T> inputs, Tensor<T> outputs, PDEDerivatives<T> derivatives)
        {
            var e = TapeEngine;
            int n = SpatialDimension;
            var advection = e.TensorMultiplyScalar(D1(derivatives, 0, 0), _velocity[0]);
            var laplacian = D2(derivatives, 0, 0, 0);
            for (int axis = 1; axis < n; axis++)
            {
                advection = e.TensorAdd(advection, e.TensorMultiplyScalar(D1(derivatives, 0, axis), _velocity[axis]));
                laplacian = e.TensorAdd(laplacian, D2(derivatives, 0, axis, axis));
            }

            var residual = e.TensorSubtract(e.TensorAdd(D1(derivatives, 0, n), advection), e.TensorMultiplyScalar(laplacian, _diffusionCoeff));
            return e.TensorSubtractScalar(residual, _sourceTerm);
        }

        /// <inheritdoc/>
        [AiDotNet.Attributes.ScalarKernel("One collocation point: a loop over at most three spatial axes of a single derivative entry each.")]
        public override T ComputeResidual(Vector<T> inputs, Vector<T> outputs, PDEDerivatives<T> derivatives)
        {
            ValidateSecondDerivatives(derivatives);

            var firstDerivs = derivatives.FirstDerivatives;
            var secondDerivs = derivatives.SecondDerivatives;

            if (firstDerivs is null || secondDerivs is null)
            {
                throw new InvalidOperationException("Derivatives were null after validation.");
            }

            // inputs = [x_1, ..., x_n, t], outputs = [c]:  c_t + sum_i v_i c_{x_i} - D sum_i c_{x_i x_i} - S = 0
            int n = SpatialDimension;
            T advection = NumOps.Zero;
            T laplacian = NumOps.Zero;
            for (int axis = 0; axis < n; axis++)
            {
                advection = NumOps.Add(advection, NumOps.Multiply(_velocity[axis], firstDerivs[0, axis]));
                laplacian = NumOps.Add(laplacian, secondDerivs[0, axis, axis]);
            }

            T residual = NumOps.Subtract(NumOps.Add(firstDerivs[0, n], advection), NumOps.Multiply(_diffusionCoeff, laplacian));
            return NumOps.Subtract(residual, _sourceTerm);
        }

        /// <inheritdoc/>
        [AiDotNet.Attributes.ScalarKernel("One collocation point: a loop over at most three spatial axes of a single derivative entry each.")]
        public PDEResidualGradient<T> ComputeResidualGradient(Vector<T> inputs, Vector<T> outputs, PDEDerivatives<T> derivatives)
        {
            ValidateSecondDerivatives(derivatives);

            var gradient = CreateGradient();
            int n = SpatialDimension;
            gradient.FirstDerivatives[0, n] = NumOps.One; // dR/d(c_t)
            for (int axis = 0; axis < n; axis++)
            {
                gradient.FirstDerivatives[0, axis] = _velocity[axis];                       // dR/d(c_{x_i})
                gradient.SecondDerivatives[0, axis, axis] = NumOps.Negate(_diffusionCoeff); // dR/d(c_{x_i x_i})
            }

            return gradient;
        }

        /// <inheritdoc/>
        public override int InputDimension => SpatialDimension + 1; // [x_1, ..., x_n, t]

        /// <inheritdoc/>
        public override int OutputDimension => 1; // [c] - concentration

        /// <inheritdoc/>
        public override string Name => SpatialDimension == 1
            ? $"1D Advection-Diffusion (D={_diffusionCoeff}, v={_velocity[0]})"
            : $"{SpatialDimension}D Advection-Diffusion (D={_diffusionCoeff}, v=({string.Join(",", _velocity)}))";
    }
}
