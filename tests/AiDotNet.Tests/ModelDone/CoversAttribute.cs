using System;

namespace AiDotNet.Tests.ModelDone;

/// <summary>
/// Names the public members of a model that a test checks against the paper, or whose documented exception it expects.
/// </summary>
/// <remarks>
/// The test needs <c>[Trait("Category", "ModelDone")]</c>, on itself or its class, so the model-done job runs it. A
/// reviewer still has to judge whether the test asks the right question.
/// </remarks>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = true)]
public sealed class CoversAttribute : Attribute
{
    /// <summary>Declares which members the test checks.</summary>
    /// <param name="model">The model's open type.</param>
    /// <param name="members">The member names; use <c>nameof</c>.</param>
    public CoversAttribute(Type model, params string[] members)
    {
        Model = model;
        Members = members;
    }

    /// <summary>The model's open type.</summary>
    public Type Model { get; }

    /// <summary>The members the test checks.</summary>
    public string[] Members { get; }
}
