namespace AiDotNet.Enums;

/// <summary>
/// How PCMCI+ decides whether x — z — y, with x and y not linked, is a collider x -&gt; z &lt;- y (Runge 2020, algorithm S2).
/// </summary>
/// <remarks>
/// <para>
/// It is one when z is not needed to make x and y independent. With limited data several separating sets can disagree about z. A triple
/// that stays undecided is ambiguous and orients nothing.
/// </para>
/// <para>
/// <b>For Beginners:</b> if a and b both cause c, then a and b are unrelated until you look at c. That pattern is what gives links
/// within one time step their direction.
/// </para>
/// </remarks>
public enum ColliderRule
{
    /// <summary>A collider when z is in fewer than half of all separating sets, and none when it is in more than half.</summary>
    Majority = 0,

    /// <summary>A collider when z is in no separating set, and none when it is in every one. Marks fewer directions, more safely.</summary>
    Conservative = 1,

    /// <summary>
    /// Looks only at the separating set the search found first, as the original PC algorithm does. Fastest, but the result can depend
    /// on the order of the variables.
    /// </summary>
    FirstSeparatingSet = 2
}
