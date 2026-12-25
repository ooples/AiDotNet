using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.Trees;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Meta;

/// <summary>
/// The inner models that ensembles use when the caller names none.
/// </summary>
internal static class DefaultMembers
{
    /// <summary>A decision tree grown until its leaves are pure.</summary>
    public static IClassifier<T> Tree<T>(int? seed)
        => new DecisionTreeClassifier<T>(new DecisionTreeClassifierOptions<T> { Seed = seed });

    /// <summary>A random forest of 100 trees, trained on every processor.</summary>
    public static IClassifier<T> Forest<T>(int? seed)
        => new RandomForestClassifier<T>(new RandomForestClassifierOptions<T> { Seed = seed, NJobs = -1 });

    /// <summary>Members that make different kinds of mistakes: bagged trees, boosted trees and a linear model.</summary>
    public static IClassifier<T>[] Mixed<T>()
        => new[] { Forest<T>(null), new HistGradientBoostingClassifier<T>(), new LinearDiscriminantAnalysis<T>() };

    /// <summary>
    /// Members for stacking, which fits each of them once per fold and once more. On five public sets nearest
    /// neighbours scored as well here as boosted trees did, in a fraction of their time: the final estimator learns
    /// how far to trust them where unscaled features make them weak.
    /// </summary>
    public static IClassifier<T>[] Stacked<T>()
        => new[] { Forest<T>(null), new KNeighborsClassifier<T>(), new LinearDiscriminantAnalysis<T>() };

    /// <summary>Gives the ensemble's seed to its own members, so that one seed repeats the whole fit.</summary>
    public static void PassSeed<T>(IEnumerable<object> members, int? seed)
    {
        if (seed is null) return;
        foreach (object member in members)
        {
            if (member is IConfigurableModel<T> model) model.GetOptions().Seed = seed;
        }
    }
}
